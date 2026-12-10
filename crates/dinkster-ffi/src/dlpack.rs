//! DLPack views of device memory this library owns, for `torch.from_dlpack`.
//!
//! The consumer never owns the memory: the deleter frees only the shape array and the
//! descriptor, so a view must not be used after the block it points into is given another use.

use std::ffi::c_void;

/// `DLDeviceType::kDLCUDA`.
pub const DL_DEVICE_CUDA: i32 = 2;

/// `DLDataTypeCode` values.
pub const DL_INT: u8 = 0;
pub const DL_UINT: u8 = 1;
pub const DL_FLOAT: u8 = 2;
pub const DL_BFLOAT: u8 = 4;

#[repr(C)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

#[repr(C)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

#[repr(C)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// Owns the descriptor and its shape array; `managed` is first so the pointers coincide.
#[repr(C)]
struct DlPackTensorBox {
    managed: DLManagedTensor,
    shape: Vec<i64>,
}

unsafe extern "C" fn delete_box(t: *mut DLManagedTensor) {
    if !t.is_null() {
        drop(Box::from_raw(t as *mut DlPackTensorBox));
    }
}

/// Describes `shape` elements of the given type at `data` on CUDA device `device_id`. The
/// caller wraps the result in a `PyCapsule` named `dltensor`; whoever consumes the capsule, or
/// the capsule's destructor when nobody did, calls the deleter.
///
/// # Safety
/// `shape` points at `ndim` values, and `data` stays mapped for as long as the view is used.
#[no_mangle]
pub unsafe extern "C" fn dk_dlpack_cuda_view(
    data: *mut c_void,
    device_id: i32,
    type_code: u8,
    type_bits: u8,
    shape: *const i64,
    ndim: i32,
) -> *mut DLManagedTensor {
    if data.is_null() || ndim < 0 || (ndim > 0 && shape.is_null()) {
        return std::ptr::null_mut();
    }
    let shape = std::slice::from_raw_parts(shape, ndim as usize).to_vec();
    let mut boxed = Box::new(DlPackTensorBox {
        managed: DLManagedTensor {
            dl_tensor: DLTensor {
                data,
                device: DLDevice {
                    device_type: DL_DEVICE_CUDA,
                    device_id,
                },
                ndim,
                dtype: DLDataType {
                    code: type_code,
                    bits: type_bits,
                    lanes: 1,
                },
                shape: std::ptr::null_mut(),
                strides: std::ptr::null_mut(),
                byte_offset: 0,
            },
            manager_ctx: std::ptr::null_mut(),
            deleter: Some(delete_box),
        },
        shape,
    });
    boxed.managed.dl_tensor.shape = boxed.shape.as_mut_ptr();
    Box::into_raw(boxed) as *mut DLManagedTensor
}

/// Frees a descriptor that no consumer took.
///
/// # Safety
/// `t` came from `dk_dlpack_cuda_view` and its deleter has not run.
#[no_mangle]
pub unsafe extern "C" fn dk_dlpack_free_unconsumed(t: *mut DLManagedTensor) {
    delete_box(t);
}
