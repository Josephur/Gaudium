//! Pure, device-independent tensor and graph scalar metadata enums.
//!
//! Discriminants preserve exact ABI compatibility with Gaudi 2 SynapseAI 1.24 so the recipe
//! compiler can lower neutral graph descriptions directly without translation tables.

/// Maximum tensor rank supported by the neutral graph description (matches `HABANA_DIM_MAX`).
pub const GRAPH_DIM_MAX: usize = 25;

/// Target device class carried by a graph description (`synDeviceType` discriminants).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DeviceType {
    Gaudi = 2,
    Gaudi2 = 4,
    Gaudi3 = 5,
}

/// Tensor role classification (`synTensorType` discriminants).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum TensorType {
    DataTensor = 0,
    ShapeTensor = 1,
    HostToDeviceTensor = 6,
}

/// Element data type (`synDataType` discriminants).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum DataType {
    Int8 = 1,
    Bf16 = 2,
    Float = 4,
    Int32 = 16,
    Uint8 = 32,
    Fp16 = 256,
    Uint32 = 1024,
    Fp8_143 = 8192,
    Fp8_152 = 16384,
    Int64 = 32768,
    Uint64 = 65536,
}

impl DataType {
    pub const fn byte_size(self) -> u64 {
        match self {
            Self::Int8 | Self::Uint8 | Self::Fp8_143 | Self::Fp8_152 => 1,
            Self::Bf16 | Self::Fp16 => 2,
            Self::Float | Self::Int32 | Self::Uint32 => 4,
            Self::Int64 | Self::Uint64 => 8,
        }
    }
}

/// Graph-level compiler attribute (`synGraphAttribute` discriminants).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GraphAttribute {
    Inference = 0,
    Quantization = 1,
    BackoffFactor = 2,
    IsHwAlignedScale = 3,
    ScaleMethodHashId = 4,
    UseDynamicQuantization = 5,
}
