// GPU ring buffer and double-buffered output management for the CUDA pipeline.
//
// GpuRingBuffer: 4-slot ring buffer for incoming raw sensor frames.
// OutputBuffer: Double-buffered RGBA output (GPU writes back, CPU reads front).

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};

use crate::Result;

const NUM_RING_SLOTS: usize = 4;
const PITCH_ALIGNMENT: usize = 64;
const RGBA_CHANNELS: usize = 4;

/// Align `val` up to the next multiple of `align`.
#[inline]
fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) / align * align
}

/// 4-slot ring buffer for incoming raw sensor frames on the GPU.
///
/// Each slot is a `CudaSlice<u8>` large enough to hold `pitch * max_height` bytes
/// where pitch is the row stride aligned to 64 bytes. Frames are uploaded via
/// `memcpy_htod` into successive slots in round-robin order.
pub struct GpuRingBuffer {
    slots: Vec<CudaSlice<u8>>,
    write_idx: usize,
    slot_size: usize,
    /// Row stride in bytes, aligned to 64 bytes.
    pub pitch: u32,
}

impl GpuRingBuffer {
    /// Allocate a new ring buffer with 4 GPU slots.
    ///
    /// `max_width` and `max_height` define the maximum frame dimensions in pixels.
    /// `max_bpp` is the maximum bytes per pixel (e.g. 1 for Mono8, 2 for Mono16).
    /// The pitch is computed as `align_up(max_width * max_bpp, 64)`.
    pub fn new(
        stream: &Arc<CudaStream>,
        max_width: u32,
        max_height: u32,
        max_bpp: u32,
    ) -> Result<Self> {
        let pitch = align_up(max_width as usize * max_bpp as usize, PITCH_ALIGNMENT);
        let slot_size = pitch * max_height as usize;

        let mut slots = Vec::with_capacity(NUM_RING_SLOTS);
        for _ in 0..NUM_RING_SLOTS {
            let buf = stream.alloc_zeros::<u8>(slot_size)?;
            slots.push(buf);
        }

        Ok(Self {
            slots,
            write_idx: 0,
            slot_size,
            pitch: pitch as u32,
        })
    }

    /// Upload a raw frame into the next ring buffer slot.
    ///
    /// Copies `data` (host memory) into the current write slot on the GPU.
    /// Only `min(data.len(), slot_size)` bytes are transferred. Returns the
    /// slot index that was written to (in the range `0..4`).
    pub fn push_frame(&mut self, stream: &Arc<CudaStream>, data: &[u8]) -> Result<usize> {
        let idx = self.write_idx % NUM_RING_SLOTS;
        let copy_len = data.len().min(self.slot_size);

        // Copy only the portion of data that fits; the device buffer is always
        // slot_size so we need the source slice to be <= dst.len().
        stream.memcpy_htod(&data[..copy_len], &mut self.slots[idx])?;

        self.write_idx = self.write_idx.wrapping_add(1);
        Ok(idx)
    }

    /// Get a reference to the device buffer at the given slot index (mod 4).
    pub fn slot(&self, idx: usize) -> &CudaSlice<u8> {
        &self.slots[idx % NUM_RING_SLOTS]
    }

    /// The byte size of each slot.
    pub fn slot_size(&self) -> usize {
        self.slot_size
    }
}

/// Double-buffered RGBA output for processed frames.
///
/// The GPU writes into the *back* buffer while the CPU reads from the *front*
/// buffer. After the GPU finishes, call `swap()` to exchange them.
pub struct OutputBuffer {
    buffers: [CudaSlice<u8>; 2],
    front: usize,
    /// Current output width in pixels.
    pub width: u32,
    /// Current output height in pixels.
    pub height: u32,
    /// Byte size of the active region (`width * height * 4`).
    pub size: usize,
}

impl OutputBuffer {
    /// Allocate a new double-buffered RGBA output.
    ///
    /// Each buffer is sized for `max_width * max_height * 4` bytes (RGBA8).
    pub fn new(
        stream: &Arc<CudaStream>,
        max_width: u32,
        max_height: u32,
    ) -> Result<Self> {
        let size = max_width as usize * max_height as usize * RGBA_CHANNELS;
        let buf0 = stream.alloc_zeros::<u8>(size)?;
        let buf1 = stream.alloc_zeros::<u8>(size)?;

        Ok(Self {
            buffers: [buf0, buf1],
            front: 0,
            width: max_width,
            height: max_height,
            size,
        })
    }

    /// Returns a mutable reference to the back buffer (the one the GPU writes to).
    pub fn back_mut(&mut self) -> &mut CudaSlice<u8> {
        let back = 1 - self.front;
        &mut self.buffers[back]
    }

    /// Swap front and back buffers so the just-written back becomes the new front.
    pub fn swap(&mut self) {
        self.front = 1 - self.front;
    }

    /// Copy the front buffer contents to a host slice.
    ///
    /// Only copies `self.size` bytes (the active region based on current
    /// width/height). `dst` must be at least `self.size` bytes long.
    pub fn read_front(&self, stream: &Arc<CudaStream>, dst: &mut [u8]) -> Result<()> {
        assert!(
            dst.len() >= self.size,
            "destination buffer too small: {} < {}",
            dst.len(),
            self.size
        );
        let front_buf = &self.buffers[self.front];
        // Create a view of only the active region so dtoh doesn't assert on
        // size mismatch when the host buffer matches current (possibly smaller)
        // dimensions rather than the full allocation.
        let view = front_buf.slice(..self.size);
        stream.memcpy_dtoh(&view, &mut dst[..self.size])?;
        Ok(())
    }

    /// Update the output dimensions and recalculate the active byte size.
    ///
    /// The underlying GPU allocations are not resized; this only changes which
    /// portion is considered active. Panics if the new dimensions exceed the
    /// allocated capacity.
    pub fn set_dimensions(&mut self, width: u32, height: u32) {
        let new_size = width as usize * height as usize * RGBA_CHANNELS;
        let capacity = self.buffers[0].len();
        assert!(
            new_size <= capacity,
            "OutputBuffer: requested {}x{} ({} bytes) exceeds allocation ({} bytes)",
            width,
            height,
            new_size,
            capacity
        );
        self.width = width;
        self.height = height;
        self.size = new_size;
    }

    /// Returns the index of the current front buffer (0 or 1).
    pub fn front_index(&self) -> usize {
        self.front
    }

    /// Returns a reference to the front buffer's device memory.
    pub fn front_slice(&self) -> &CudaSlice<u8> {
        &self.buffers[self.front]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::CudaContext;

    #[test]
    fn test_ring_buffer_creation() {
        let ctx = CudaContext::new(0).expect("No CUDA device");
        let stream = ctx.default_stream();

        // 640x480 at 1 bpp => pitch should be align_up(640, 64) = 640 (already aligned)
        let rb = GpuRingBuffer::new(&stream, 640, 480, 1).expect("Failed to create ring buffer");
        assert_eq!(rb.pitch, 640);
        assert_eq!(rb.pitch as usize % PITCH_ALIGNMENT, 0);
        assert_eq!(rb.slot_size(), 640 * 480);

        // 641x480 at 1 bpp => pitch should be align_up(641, 64) = 704
        let rb2 = GpuRingBuffer::new(&stream, 641, 480, 1).expect("Failed to create ring buffer");
        assert_eq!(rb2.pitch, 704);
        assert_eq!(rb2.pitch as usize % PITCH_ALIGNMENT, 0);
        assert_eq!(rb2.slot_size(), 704 * 480);

        // 640x480 at 2 bpp => pitch should be align_up(1280, 64) = 1280
        let rb3 = GpuRingBuffer::new(&stream, 640, 480, 2).expect("Failed to create ring buffer");
        assert_eq!(rb3.pitch, 1280);
        assert_eq!(rb3.pitch as usize % PITCH_ALIGNMENT, 0);

        println!("Ring buffer creation: all pitch alignment checks passed");
    }

    #[test]
    fn test_ring_buffer_push_and_wrap() {
        let ctx = CudaContext::new(0).expect("No CUDA device");
        let stream = ctx.default_stream();

        let mut rb =
            GpuRingBuffer::new(&stream, 64, 4, 1).expect("Failed to create ring buffer");

        // Slot size: pitch=64, height=4 => 256 bytes
        assert_eq!(rb.slot_size(), 256);

        // Push 5 frames and track which slot indices are returned.
        let frame_data = vec![0xABu8; 256];
        let mut indices = Vec::new();
        for _ in 0..5 {
            let idx = rb.push_frame(&stream, &frame_data).expect("push_frame failed");
            indices.push(idx);
        }

        // Expect indices: 0, 1, 2, 3, 0 (wraps around)
        assert_eq!(indices, vec![0, 1, 2, 3, 0]);

        // Verify we can read back the data from slot 0 (the last write).
        stream.synchronize().expect("sync failed");
        let slot0 = rb.slot(0);
        let readback: Vec<u8> = stream.memcpy_dtov(slot0).expect("dtov failed");
        assert_eq!(readback.len(), 256);
        assert!(readback.iter().all(|&b| b == 0xAB));

        // Also test that slot(4) == slot(0) (modular access).
        let slot4_ptr = rb.slot(4) as *const CudaSlice<u8>;
        let slot0_ptr = rb.slot(0) as *const CudaSlice<u8>;
        assert_eq!(slot4_ptr, slot0_ptr);

        println!("Ring buffer push + wrap-around: all checks passed");
    }

    #[test]
    fn test_output_buffer_roundtrip() {
        let ctx = CudaContext::new(0).expect("No CUDA device");
        let stream = ctx.default_stream();

        let mut out =
            OutputBuffer::new(&stream, 16, 8).expect("Failed to create output buffer");

        // Output is 16x8 RGBA => 512 bytes
        assert_eq!(out.size, 16 * 8 * 4);
        assert_eq!(out.width, 16);
        assert_eq!(out.height, 8);

        // Write a test pattern into the back buffer via htod.
        let pattern: Vec<u8> = (0..512).map(|i| (i % 256) as u8).collect();
        let back = out.back_mut();
        stream
            .memcpy_htod(pattern.as_slice(), back)
            .expect("htod failed");

        // Swap so the pattern is now on the front.
        out.swap();

        // Read front buffer back to host.
        let mut readback = vec![0u8; 512];
        out.read_front(&stream, &mut readback)
            .expect("read_front failed");
        stream.synchronize().expect("sync failed");

        assert_eq!(readback, pattern);

        // Test set_dimensions: shrink to 8x4.
        out.set_dimensions(8, 4);
        assert_eq!(out.size, 8 * 4 * 4);
        assert_eq!(out.width, 8);
        assert_eq!(out.height, 4);

        // Read the smaller region.
        let mut small_readback = vec![0u8; 8 * 4 * 4];
        out.read_front(&stream, &mut small_readback)
            .expect("read_front after resize failed");
        stream.synchronize().expect("sync failed");

        // First 128 bytes should match the original pattern's first 128 bytes.
        assert_eq!(&small_readback[..], &pattern[..128]);

        println!("Output buffer roundtrip: all checks passed");
    }
}
