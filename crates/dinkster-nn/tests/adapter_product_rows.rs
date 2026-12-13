// Measurement on the experiment branch, not a regression test: error of the two adapter products at 1024-row runs
// against the whole sequence, each against an f64 host reference.
use dinkster_hal::{CudaBackend, DType, ManagedWorkspace};
use half::bf16;

#[test]
fn rows() {
    if CudaBackend::device_count() == 0 {
        return;
    }
    let be = CudaBackend::new(8 << 30).unwrap();
    let s = be.compute_stream();
    let (m, k, n) = (8192usize, 5120usize, 5120usize);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    };
    for r in [16usize, 128, 384] {
        let x: Vec<bf16> = (0..m * k).map(|_| bf16::from_f32(next() * 4.0)).collect();
        let a: Vec<bf16> = (0..r * k).map(|_| bf16::from_f32(next() * 0.02)).collect();
        let b: Vec<bf16> = (0..n * r).map(|_| bf16::from_f32(next() * 0.002)).collect();
        let al = |v: usize| (v + 4095) & !4095;
        let (ox, oa, ob) = (0, al(m * k * 2), al(m * k * 2) + al(r * k * 2));
        let omid = ob + al(n * r * 2);
        let omid32 = omid + al(m * r * 2);
        let oy = omid32 + al(m * r * 4);
        let total = oy + al(m * n * 2);
        let ws = ManagedWorkspace::with_bytes(&be, total).unwrap();
        ws.upload_slice(ox, &x, s).unwrap();
        ws.upload_slice(oa, &a, s).unwrap();
        ws.upload_slice(ob, &b, s).unwrap();
        // host reference rows
        let rows: Vec<usize> = (0..256).map(|i| i * 31 + (i % 7) * 1001 % 8000).map(|v| v % m).collect();
        let mut ref_mid = vec![0f64; rows.len() * r];
        for (ri, &row) in rows.iter().enumerate() {
            for j in 0..r {
                let mut acc = 0f64;
                for t in 0..k {
                    acc += x[row * k + t].to_f64() * a[j * k + t].to_f64();
                }
                ref_mid[ri * r + j] = acc;
            }
        }
        let mut ref_y = vec![0f64; rows.len() * n];
        for ri in 0..rows.len() {
            for o in 0..n {
                let mut acc = 0f64;
                for j in 0..r {
                    acc += ref_mid[ri * r + j] * b[o * r + j].to_f64();
                }
                ref_y[ri * n + o] = acc;
            }
        }
        for (label, chunk) in [("whole", m), ("1024", 1024usize), ("3072", 3072)] {
            unsafe {
                let mut row = 0;
                while row < m {
                    let rr = (m - row).min(chunk);
                    be.gemm_float_raw(
                        ws.ptr_offset(ox + row * k * 2),
                        ws.ptr_offset(oa),
                        std::ptr::null(),
                        ws.ptr_offset(omid + row * r * 2),
                        rr, r, k, DType::BF16, 1.0, 0.0,
                    )
                    .unwrap();
                    be.gemm_float_raw(
                        ws.ptr_offset(omid + row * r * 2),
                        ws.ptr_offset(ob),
                        std::ptr::null(),
                        ws.ptr_offset(oy + row * n * 2),
                        rr, n, r, DType::BF16, 1.0, 0.0,
                    )
                    .unwrap();
                    row += rr;
                }
            }
            let mid: Vec<bf16> = ws.download_vec::<u16>(omid, m * r).unwrap().into_iter().map(bf16::from_bits).collect();
            let y: Vec<bf16> = ws.download_vec::<u16>(oy, m * n).unwrap().into_iter().map(bf16::from_bits).collect();
            let (mut em, mut nm, mut ey, mut ny) = (0f64, 0f64, 0f64, 0f64);
            for (ri, &row) in rows.iter().enumerate() {
                for j in 0..r {
                    let d = mid[row * r + j].to_f64() - ref_mid[ri * r + j];
                    em += d * d;
                    nm += ref_mid[ri * r + j].powi(2);
                }
                for o in 0..n {
                    let d = y[row * n + o].to_f64() - ref_y[ri * n + o];
                    ey += d * d;
                    ny += ref_y[ri * n + o].powi(2);
                }
            }
            println!("rank {r} rows {label}: mid rel err {:.3e}, y rel err {:.3e}", (em / nm).sqrt(), (ey / ny).sqrt());
        }
    }
}
