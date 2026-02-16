#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    Mono8,
    Mono12,
    Mono16,
    RGB8,
    BayerRG8,
    BayerRG12,
    BayerRG16,
    PolarizedMono8,
    PolarizedMono12,
    PolarizedMono16,
}

impl PixelFormat {
    /// Bytes per pixel (for packed formats; 12-bit formats use 16-bit storage).
    pub fn bytes_per_pixel(&self) -> usize {
        match self {
            Self::Mono8 | Self::PolarizedMono8 | Self::BayerRG8 => 1,
            Self::Mono12 | Self::Mono16 | Self::PolarizedMono12 | Self::PolarizedMono16
            | Self::BayerRG12 | Self::BayerRG16 => 2,
            Self::RGB8 => 3,
        }
    }

    /// Whether this format contains polarization data in a quad-Bayer layout.
    pub fn is_polarized(&self) -> bool {
        matches!(
            self,
            Self::PolarizedMono8 | Self::PolarizedMono12 | Self::PolarizedMono16
        )
    }

    /// Whether this format is a Bayer mosaic.
    pub fn is_bayer(&self) -> bool {
        matches!(self, Self::BayerRG8 | Self::BayerRG12 | Self::BayerRG16)
    }

    /// Maximum value for a single channel sample.
    pub fn max_value(&self) -> u16 {
        match self {
            Self::Mono8 | Self::PolarizedMono8 | Self::BayerRG8 | Self::RGB8 => 255,
            Self::Mono12 | Self::PolarizedMono12 | Self::BayerRG12 => 4095,
            Self::Mono16 | Self::PolarizedMono16 | Self::BayerRG16 => 65535,
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Mono8 => "Mono8",
            Self::Mono12 => "Mono12",
            Self::Mono16 => "Mono16",
            Self::RGB8 => "RGB8",
            Self::BayerRG8 => "BayerRG8",
            Self::BayerRG12 => "BayerRG12",
            Self::BayerRG16 => "BayerRG16",
            Self::PolarizedMono8 => "PolarMono8",
            Self::PolarizedMono12 => "PolarMono12",
            Self::PolarizedMono16 => "PolarMono16",
        }
    }
}

impl std::fmt::Display for PixelFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.display_name())
    }
}
