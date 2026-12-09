//! Single-op checks of shared GPU kernels on whichever device backend the build enables (CUDA by
//! default, or `--features rocm`): every lane of the decode kernels sees the whole warp sum, the
//! GQA decode fallback covers head dims above 128, the W4A8 GEMV reads the activation tail when K
//! is not a multiple of 16, and the flash-attention entry points reject query heads that kv heads
//! do not divide. Each test skips without a device.

use dinkster_hal::{CudaBackend, VmmAllocation};
use half::bf16;
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::Arc;

struct Gpu(Arc<CudaBackend>);

impl Gpu {
    fn open() -> Option<Self> {
        if CudaBackend::device_count() == 0 {
            eprintln!("no GPU device; skipping");
            return None;
        }
        Some(Self(CudaBackend::new(2 << 30).expect("open device")))
    }

    fn upload(&self, data: &[u8]) -> VmmAllocation {
        let mem = VmmAllocation::alloc(&self.0, data.len().max(256)).expect("device alloc");
        mem.copy_from_host_async(0, data, self.0.compute_stream())
            .expect("upload");
        self.0.sync_compute().expect("sync");
        mem
    }

    fn bf16s(&self, v: &[f32]) -> VmmAllocation {
        self.upload(bytemuck::cast_slice(
            &v.iter().map(|&x| bf16::from_f32(x)).collect::<Vec<_>>(),
        ))
    }

    fn sync(&self) {
        self.0.sync_compute().expect("sync");
    }
}

fn read_bf16(m: &VmmAllocation, n: usize) -> Vec<f32> {
    m.download_vec::<bf16>(0, n)
        .expect("download")
        .into_iter()
        .map(f32::from)
        .collect()
}

fn rb(v: f32) -> f32 {
    f32::from(bf16::from_f32(v))
}

/// Deterministic values in [-scale, scale), already rounded through BF16.
fn values(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            rb((((s >> 40) as f32) / 8_388_608.0 - 1.0) * scale)
        })
        .collect()
}

fn assert_close(what: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= atol + rtol * w.abs(),
            "{what}: element {i} got {g}, want {w}"
        );
    }
}

#[test]
fn decode_kernels_use_the_whole_warp_sum_in_every_lane() {
    let Some(gpu) = Gpu::open() else { return };
    let s = gpu.0.compute_stream();

    // QK RMSNorm + RoPE decode: rstd comes from a warp sum over the head dimension.
    let (h_q, h_k, hd, max_seq, pos) = (3usize, 1usize, 128usize, 8usize, 5usize);
    let half = hd / 2;
    let (q, k, qw) = (
        values(1, h_q * hd, 2.0),
        values(2, h_k * hd, 2.0),
        values(3, hd, 1.0),
    );
    let (cos, sin) = (
        values(4, max_seq * half, 1.0),
        values(5, max_seq * half, 1.0),
    );
    let (dq, dk, dqw) = (gpu.bf16s(&q), gpu.bf16s(&k), gpu.bf16s(&qw));
    let dcos = gpu.upload(bytemuck::cast_slice(&cos));
    let dsin = gpu.upload(bytemuck::cast_slice(&sin));
    let dpos = gpu.upload(bytemuck::cast_slice(&[pos as i32]));
    unsafe {
        dinkster_kernels::dk_qk_rms_rope_decode_bf16(
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dqw.as_mut_ptr(),
            null(),
            dcos.as_mut_ptr() as *const f32,
            dsin.as_mut_ptr() as *const f32,
            dpos.as_mut_ptr() as *const i32,
            h_q as i32,
            h_k as i32,
            hd as i32,
            max_seq as i32,
            1e-6,
            0,
            s,
        );
    }
    gpu.sync();
    let mut want = q.clone();
    for (h, v) in q.chunks(hd).enumerate() {
        let rstd = 1.0 / (v.iter().map(|a| a * a).sum::<f32>() / hd as f32 + 1e-6).sqrt();
        for i in 0..half {
            let x0 = rb(rb(v[i] * rstd) * qw[i]);
            let x1 = rb(rb(v[half + i] * rstd) * qw[half + i]);
            let (c, sn) = (cos[pos * half + i], sin[pos * half + i]);
            want[h * hd + i] = rb(x0 * c - x1 * sn);
            want[h * hd + half + i] = rb(x1 * c + x0 * sn);
        }
    }
    assert_close(
        "qk rms rope decode",
        &read_bf16(&dq, h_q * hd),
        &want,
        1e-3,
        2e-2,
    );

    // GQA decode fallback: each score is a warp sum of q . k over the head dimension.
    check_gqa_decode_fallback(&gpu, 64);
}

#[test]
fn gqa_decode_fallback_covers_head_dims_above_128() {
    let Some(gpu) = Gpu::open() else { return };
    for hd in [200, 256] {
        check_gqa_decode_fallback(&gpu, hd);
    }
}

/// Runs the GQA decode fallback over cache rows [0, pos) without appending a row and checks every
/// output element against an FP64 host softmax.
fn check_gqa_decode_fallback(gpu: &Gpu, hd: usize) {
    let (hq, hkv, max_kv, pos) = (4usize, 1usize, 16usize, 9usize);
    let s = gpu.0.compute_stream();
    let q = values(6, hq * hd, 2.0);
    let kc = values(7, max_kv * hkv * hd, 2.0);
    let vc = values(8, max_kv * hkv * hd, 1.0);
    let (dq, dkc, dvc) = (gpu.bf16s(&q), gpu.bf16s(&kc), gpu.bf16s(&vc));
    let dpos = gpu.upload(bytemuck::cast_slice(&[pos as i32]));
    let out = gpu.upload(&vec![0u8; hq * hd * 2]);
    unsafe {
        dinkster_kernels::dk_gqa_decode_fallback_bf16(
            dq.as_mut_ptr(),
            dkc.as_mut_ptr(),
            dvc.as_mut_ptr(),
            null_mut::<c_void>(),
            null_mut::<c_void>(),
            dpos.as_mut_ptr() as *const i32,
            out.as_mut_ptr(),
            max_kv as i32,
            hq as i32,
            hkv as i32,
            hd as i32,
            s,
        );
    }
    gpu.sync();
    // Without a new row the kernel attends to cache rows [0, pos).
    let scale = 1.0 / (hd as f64).sqrt();
    let mut want = vec![0.0f32; hq * hd];
    for h in 0..hq {
        let sc: Vec<f64> = (0..pos)
            .map(|t| {
                (0..hd)
                    .map(|e| q[h * hd + e] as f64 * kc[t * hd + e] as f64)
                    .sum::<f64>()
                    * scale
            })
            .collect();
        let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
        let l: f64 = w.iter().sum();
        for e in 0..hd {
            want[h * hd + e] = rb((w
                .iter()
                .enumerate()
                .map(|(t, wt)| wt * vc[t * hd + e] as f64)
                .sum::<f64>()
                / l) as f32);
        }
    }
    assert_close(
        &format!("gqa decode fallback head_dim {hd}"),
        &read_bf16(&out, hq * hd),
        &want,
        2e-3,
        8e-3,
    );
}

#[test]
fn w4a8_gemv_reads_the_activation_tail_when_k_is_not_a_multiple_of_16() {
    let Some(gpu) = Gpu::open() else { return };
    // K = 200 with groups of 8 takes the generic path; 192 activations fill whole 16-byte
    // vectors and the last 8 form the tail. Every weight decodes to 1 (codebook 1.0, group scale
    // E4M3 0x38 = 1.0) and every activation is 1, so the dot product is exactly K.
    let (n, k, gs) = (3usize, 200usize, 8usize);
    let act = gpu.upload(&vec![1u8; k]);
    let w = gpu.upload(&vec![0xffu8; n * k / 2]);
    let sr = gpu.upload(&vec![0x38u8; n * k / gs]);
    let ones = gpu.upload(bytemuck::cast_slice(&[1.0f32; 16]));
    let out = gpu.upload(&vec![0u8; n * 2]);
    unsafe {
        dinkster_kernels::dk_w4a8_gemv_i8act_bf16(
            act.as_mut_ptr() as *const i8,
            ones.as_mut_ptr() as *const f32,
            w.as_mut_ptr() as *const u8,
            sr.as_mut_ptr() as *const u8,
            ones.as_mut_ptr() as *const f32,
            ones.as_mut_ptr() as *const f32,
            null(),
            null(),
            out.as_mut_ptr(),
            n as i32,
            k as i32,
            gs as i32,
            gpu.0.compute_stream(),
        );
    }
    gpu.sync();
    assert_eq!(read_bf16(&out, n), vec![k as f32; n]);
}

#[test]
fn flash_attn_rejects_query_heads_that_kv_heads_do_not_divide() {
    let Some(gpu) = Gpu::open() else { return };
    let buf = gpu.upload(&vec![0u8; 1 << 16]);
    let p = buf.as_mut_ptr();
    for d in [64, 128] {
        for f in [
            dinkster_kernels::dk_flash_attn_bf16,
            dinkster_kernels::dk_flash_attn_f16,
        ] {
            let rc = unsafe {
                f(
                    p,
                    0,
                    0,
                    p,
                    0,
                    0,
                    p,
                    0,
                    0,
                    p,
                    1,
                    4,
                    4,
                    4,
                    3,
                    d,
                    0,
                    gpu.0.compute_stream(),
                )
            };
            assert_eq!(rc, -1, "hq 4, hkv 3, head_dim {d}");
        }
    }
}
