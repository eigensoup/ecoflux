//! Metal backend: the CG loop runs on the GPU in f32, with all scalars kept on the device.
//!
//! Iterations are encoded in batches per command buffer, starting at [`FIRST_BATCH`] and doubling
//! up to [`MAX_BATCH`]. Convergence is tested on the GPU after every iteration; once it holds, the
//! remaining dispatches of the batch return immediately, so the result is exactly the iterate at
//! which the tolerance was first met. The host only reads the stop flag between batches.

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};

use crate::model::{Landscape, Solution, SolveOptions};
use crate::{Error, Result};

const SOURCE: &str = include_str!("kernels.metal");
/// CG iterations in the first command buffer.
pub const FIRST_BATCH: usize = 16;
/// Largest number of CG iterations per command buffer.
pub const MAX_BATCH: usize = 256;
const TG_1D: usize = 256;
const TG_2D: (usize, usize) = (32, 8);

type Device = ProtocolObject<dyn MTLDevice>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    rows: u32,
    cols: u32,
    n: u32,
    alpha: f32,
    tol2: f32,
}

/// Name of the default Metal device, if any.
pub fn device_name() -> Option<String> {
    MTLCreateSystemDefaultDevice().map(|d| d.name().to_string())
}

/// A Metal device with the CG pipelines compiled.
pub struct MetalSolver {
    device: Retained<Device>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    init: Pipeline,
    matvec: Pipeline,
    update: Pipeline,
    direction: Pipeline,
    reduce: Pipeline,
}

impl MetalSolver {
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| Error::Unavailable("no Metal device".into()))?;
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None)
            .map_err(|e| Error::Gpu(format!("compiling kernels: {}", e.localizedDescription())))?;
        let pipeline = |name: &str| -> Result<Pipeline> {
            let f = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| Error::Gpu(format!("missing kernel {name}")))?;
            device
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| Error::Gpu(format!("pipeline {name}: {}", e.localizedDescription())))
        };
        let queue = device.newCommandQueue().ok_or_else(|| Error::Gpu("no command queue".into()))?;
        Ok(Self {
            init: pipeline("cg_init")?,
            matvec: pipeline("cg_matvec")?,
            update: pipeline("cg_update")?,
            direction: pipeline("cg_direction")?,
            reduce: pipeline("cg_reduce")?,
            queue,
            device,
        })
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    fn buffer(&self, bytes: usize) -> Result<Buffer> {
        let max = self.device.maxBufferLength();
        if bytes > max {
            return Err(Error::Gpu(format!(
                "buffer of {bytes} bytes exceeds the device limit of {max}; tile the landscape"
            )));
        }
        self.device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Gpu(format!("allocating {bytes} bytes")))
    }

    fn buffer_from(&self, data: &[f32]) -> Result<Buffer> {
        let b = self.buffer(std::mem::size_of_val(data))?;
        // SAFETY: the buffer is shared, at least as long as `data`, and not in use by the GPU.
        unsafe { contents::<f32>(&b, data.len()).copy_from_slice(data) };
        Ok(b)
    }

    /// Solve on the GPU.
    pub fn solve(&self, land: &Landscape, opts: &SolveOptions) -> Result<Solution> {
        land.validate()?;
        opts.validate()?;
        let (rows, cols, n) = (land.rows, land.cols, land.len());
        if n == 0 {
            return Ok(empty(self.device_name()));
        }
        if n > u32::MAX as usize {
            return Err(Error::Invalid("more than 2^32 pixels; tile the landscape".into()));
        }
        let bnorm = land
            .habitat
            .iter()
            .zip(&land.permeability)
            .filter(|(_, p)| **p > 0.0)
            .map(|(h, _)| (*h as f64) * (*h as f64))
            .sum::<f64>()
            .sqrt();
        if bnorm == 0.0 {
            return Ok(Solution { visits: vec![0.0; n], ..empty(self.device_name()) });
        }

        let tol2 = (opts.rtol * bnorm) * (opts.rtol * bnorm);
        let params =
            Params { rows: rows as u32, cols: cols as u32, n: n as u32, alpha: opts.alpha() as f32, tol2: tol2 as f32 };
        let f = std::mem::size_of::<f32>();
        let p = self.buffer_from(&land.permeability)?;
        let r = self.buffer_from(&land.habitat)?;
        let x = self.buffer(n * f)?;
        let d = self.buffer(n * f)?;
        let q = self.buffer(n * f)?;
        let groups_1d = n.div_ceil(TG_1D);
        let gx = cols.div_ceil(TG_2D.0);
        let gy = rows.div_ceil(TG_2D.1);
        let groups_2d = gx * gy;
        let partials = self.buffer(groups_1d.max(groups_2d) * 2 * f)?;
        let scalars = self.buffer(5 * f)?;
        let max_iter = opts.max_iter;
        let history = self.buffer((max_iter + 1) * f)?;

        let size = |w: usize, h: usize| MTLSize { width: w, height: h, depth: 1 };
        let reduce_threads = self.reduce.maxTotalThreadsPerThreadgroup().min(1024);

        let enc_reduce = |enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, count: usize, mode: u32, it: u32| {
            let count = count as u32;
            enc.setComputePipelineState(&self.reduce);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&partials), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&scalars), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&history), 0, 2);
                set_bytes(enc, &count, 3);
                set_bytes(enc, &mode, 4);
                set_bytes(enc, &it, 5);
                set_bytes(enc, &params, 6);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(reduce_threads, 1));
        };

        // Initialise.
        let cb = self.queue.commandBuffer().ok_or_else(|| Error::Gpu("command buffer".into()))?;
        let enc = cb.computeCommandEncoder().ok_or_else(|| Error::Gpu("encoder".into()))?;
        enc.setComputePipelineState(&self.init);
        unsafe {
            for (i, b) in [&p, &x, &r, &d, &partials].into_iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, i);
            }
            set_bytes(&enc, &params, 5);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups_1d, 1), size(TG_1D, 1));
        enc_reduce(&enc, groups_1d, 2, 0);
        enc.endEncoding();
        run(&cb)?;

        let mut done = 0usize;
        let mut stop_at = None;
        let read_rr = |k: usize| -> f64 {
            // SAFETY: history holds max_iter + 1 floats; the GPU is idle after `run`.
            unsafe { contents::<f32>(&history, max_iter + 1)[k] as f64 }
        };
        if read_rr(0) <= tol2 {
            stop_at = Some(0);
        }
        let mut next_batch = FIRST_BATCH;
        while stop_at.is_none() && done < max_iter {
            let batch = next_batch.min(max_iter - done);
            next_batch = (next_batch * 2).min(MAX_BATCH);
            let cb = self.queue.commandBuffer().ok_or_else(|| Error::Gpu("command buffer".into()))?;
            let enc = cb.computeCommandEncoder().ok_or_else(|| Error::Gpu("encoder".into()))?;
            for k in 0..batch {
                let it = (done + k + 1) as u32;
                enc.setComputePipelineState(&self.matvec);
                unsafe {
                    for (i, b) in [&p, &d, &q, &partials].into_iter().enumerate() {
                        enc.setBuffer_offset_atIndex(Some(b), 0, i);
                    }
                    set_bytes(&enc, &params, 4);
                    enc.setBuffer_offset_atIndex(Some(&scalars), 0, 5);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(size(gx, gy), size(TG_2D.0, TG_2D.1));
                enc_reduce(&enc, groups_2d, 0, it);

                enc.setComputePipelineState(&self.update);
                unsafe {
                    for (i, b) in [&p, &x, &r, &d, &q, &partials].into_iter().enumerate() {
                        enc.setBuffer_offset_atIndex(Some(b), 0, i);
                    }
                    set_bytes(&enc, &params, 6);
                    enc.setBuffer_offset_atIndex(Some(&scalars), 0, 7);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups_1d, 1), size(TG_1D, 1));
                enc_reduce(&enc, groups_1d, 1, it);

                enc.setComputePipelineState(&self.direction);
                unsafe {
                    for (i, b) in [&p, &r, &d].into_iter().enumerate() {
                        enc.setBuffer_offset_atIndex(Some(b), 0, i);
                    }
                    set_bytes(&enc, &params, 3);
                    enc.setBuffer_offset_atIndex(Some(&scalars), 0, 4);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups_1d, 1), size(TG_1D, 1));
            }
            enc.endEncoding();
            run(&cb)?;
            // SAFETY: scalars holds 5 words; the GPU is idle after `run`.
            let flag = unsafe { contents::<u32>(&scalars, 5)[4] } as usize;
            if flag > 0 {
                stop_at = Some(flag);
                done = flag;
            } else {
                done += batch;
                let rr = read_rr(done);
                if !rr.is_finite() {
                    return Err(Error::Gpu(format!("residual became non-finite by iteration {done}")));
                }
            }
        }

        let rr_final = read_rr(done);
        let rel = rr_final.max(0.0).sqrt() / bnorm;
        // SAFETY: the GPU is idle; x holds n floats.
        let phi = unsafe { contents::<f32>(&x, n) };
        let visits = phi.iter().zip(&land.permeability).map(|(x, p)| x * p).collect();
        Ok(Solution {
            visits,
            iterations: done,
            relative_residual: rel,
            converged: stop_at.is_some() || rel <= opts.rtol,
            device: self.device_name(),
        })
    }
}

fn empty(device: String) -> Solution {
    Solution { visits: vec![], iterations: 0, relative_residual: 0.0, converged: true, device }
}

/// # Safety
/// `b` must hold at least `len` values of `T` and not be in use by the GPU, and no other slice
/// of the same buffer may be alive. (Metal buffers are shared memory behind a shared handle.)
#[allow(clippy::mut_from_ref)]
unsafe fn contents<T>(b: &Buffer, len: usize) -> &mut [T] {
    unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast::<T>(), len) }
}

/// # Safety
/// `index` must match a `constant` argument of type `T` in the bound kernel.
unsafe fn set_bytes<T>(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, v: &T, index: usize) {
    unsafe { enc.setBytes_length_atIndex(NonNull::from(v).cast::<c_void>(), std::mem::size_of::<T>(), index) }
}

fn run(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<()> {
    cb.commit();
    cb.waitUntilCompleted();
    if cb.status() == MTLCommandBufferStatus::Error {
        let msg = cb.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
        return Err(Error::Gpu(format!("command buffer failed: {msg}")));
    }
    Ok(())
}
