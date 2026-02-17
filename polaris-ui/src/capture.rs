use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::mpsc;
use std::thread;

use eframe::egui;
use polaris_core::frame::Frame;

/// Returns ~/polaris-captures/, creating it if needed.
pub fn capture_dir() -> PathBuf {
    let dir = dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("polaris-captures");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Timestamp string for filenames: YYYYMMDD_HHMMSS_fff
fn timestamp_string() -> String {
    chrono::Local::now().format("%Y%m%d_%H%M%S_%3f").to_string()
}

/// Save a single capture: PNG (rendered view) + TIFF (raw sensor data).
/// Runs I/O on a background thread to avoid blocking the UI.
pub fn save_capture(frame: Frame, pixels: &[egui::Color32], w: u32, h: u32) {
    let dir = capture_dir();
    let ts = timestamp_string();

    // Clone pixels for the background thread
    let pixels_rgba: Vec<u8> = pixels
        .iter()
        .flat_map(|c| [c.r(), c.g(), c.b(), c.a()])
        .collect();
    let pw = w;
    let ph = h;

    thread::Builder::new()
        .name("polaris-capture-io".into())
        .spawn(move || {
            // Save rendered PNG
            let png_path = dir.join(format!("capture_{ts}.png"));
            if let Err(e) = save_png(&png_path, &pixels_rgba, pw, ph) {
                log::error!("Failed to save PNG {}: {e}", png_path.display());
            } else {
                log::info!("Saved capture: {}", png_path.display());
            }

            // Save raw TIFF
            let tiff_path = dir.join(format!("capture_{ts}_raw.tiff"));
            if let Err(e) = save_raw_tiff(&tiff_path, &frame) {
                log::error!("Failed to save TIFF {}: {e}", tiff_path.display());
            } else {
                log::info!("Saved raw: {}", tiff_path.display());
            }
        })
        .ok();
}

fn save_png(path: &PathBuf, rgba: &[u8], w: u32, h: u32) -> Result<(), Box<dyn std::error::Error>> {
    let img = image::RgbaImage::from_raw(w, h, rgba.to_vec())
        .ok_or("failed to create image buffer")?;
    img.save(path)?;
    Ok(())
}

fn save_raw_tiff(path: &PathBuf, frame: &Frame) -> Result<(), Box<dyn std::error::Error>> {
    let bpp = frame.pixel_format.bytes_per_pixel();
    let f = std::fs::File::create(path)?;
    let enc = image::codecs::tiff::TiffEncoder::new(f);
    let color = match bpp {
        1 => image::ExtendedColorType::L8,
        2 => image::ExtendedColorType::L16,
        3 => image::ExtendedColorType::Rgb8,
        _ => image::ExtendedColorType::L8,
    };
    enc.encode(&frame.data, frame.width, frame.height, color)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

pub enum RecordingMessage {
    Frame(Frame),
    Stop,
}

/// Binary recording file magic + header layout:
/// - Magic: "POLARIS_RAW\0" (12 bytes)
/// - version: u32
/// - width: u32
/// - height: u32
/// - pixel_format: u32 (bytes_per_pixel as proxy)
/// - bpp: u32
/// - frame_count: u64
/// Then per frame:
/// - timestamp_ns: u64
/// - frame_id: u64
/// - data: [u8; width * height * bpp]
const MAGIC: &[u8; 12] = b"POLARIS_RAW\0";
const HEADER_SIZE: u64 = 12 + 4 + 4 + 4 + 4 + 4 + 8; // 40 bytes

pub fn spawn_recording_thread(
    width: u32,
    height: u32,
    pixel_format: polaris_core::pixel_format::PixelFormat,
) -> mpsc::Sender<RecordingMessage> {
    let (tx, rx) = mpsc::channel::<RecordingMessage>();
    let bpp = pixel_format.bytes_per_pixel() as u32;

    thread::Builder::new()
        .name("polaris-recorder".into())
        .spawn(move || {
            let dir = capture_dir();
            let ts = timestamp_string();
            let path = dir.join(format!("recording_{ts}.polraw"));

            let file = match std::fs::File::create(&path) {
                Ok(f) => f,
                Err(e) => {
                    log::error!("Failed to create recording file: {e}");
                    return;
                }
            };
            let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, file);

            // Write header with frame_count = 0 (patched on stop)
            let _ = writer.write_all(MAGIC);
            let _ = writer.write_all(&1u32.to_le_bytes()); // version
            let _ = writer.write_all(&width.to_le_bytes());
            let _ = writer.write_all(&height.to_le_bytes());
            let _ = writer.write_all(&(pixel_format.bytes_per_pixel() as u32).to_le_bytes());
            let _ = writer.write_all(&bpp.to_le_bytes());
            let _ = writer.write_all(&0u64.to_le_bytes()); // frame_count placeholder

            let mut frame_count: u64 = 0;
            log::info!("Recording started: {}", path.display());

            for msg in rx {
                match msg {
                    RecordingMessage::Frame(frame) => {
                        let _ = writer.write_all(&frame.timestamp_ns.to_le_bytes());
                        let _ = writer.write_all(&frame.frame_id.to_le_bytes());
                        let _ = writer.write_all(&frame.data);
                        frame_count += 1;
                    }
                    RecordingMessage::Stop => break,
                }
            }

            // Flush and patch frame_count in header
            if let Err(e) = writer.flush() {
                log::error!("Failed to flush recording: {e}");
            }
            let inner = writer.into_inner().ok();
            if let Some(mut file) = inner {
                // frame_count is at offset 32 (after magic+version+w+h+pf+bpp)
                let fc_offset = HEADER_SIZE - 8;
                if file.seek(SeekFrom::Start(fc_offset)).is_ok() {
                    let _ = file.write_all(&frame_count.to_le_bytes());
                }
            }
            log::info!("Recording stopped: {} frames -> {}", frame_count, path.display());
        })
        .expect("failed to spawn recording thread");

    tx
}
