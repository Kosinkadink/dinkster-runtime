use super::*;
use dinkster_hal::ManagedWorkspace;
use dinkster_nn::adapter_hooks::{AdapterHookRuntime, LayerTargetDesc, RowMask};

pub struct Bypass {
    backend: Arc<CudaBackend>,
    rt: AdapterHookRuntime,
    before: GpuEvent,
    after: GpuEvent,
    scratch: ManagedWorkspace,
    grid: Option<(usize, usize)>,
    targets: Vec<LayerTargetDesc>,
}

fn targets() -> Vec<LayerTargetDesc> {
    let mut targets = Vec::new();
    for i in 0..30 {
        let p = format!("layers.{i}");
        targets.push(LayerTargetDesc::fused_siblings(
            format!("{p}.attention.qkv"),
            ["q", "k", "v"]
                .map(|s| (format!("{p}.attention.to_{s}"), 3840))
                .to_vec(),
            3840,
        ));
        for (name, input, output) in [
            ("attention.to_out.0", 3840, 3840),
            ("feed_forward.w1", 3840, 10240),
            ("feed_forward.w2", 10240, 3840),
            ("feed_forward.w3", 3840, 10240),
        ] {
            let key = format!("{p}.{name}");
            targets.push(LayerTargetDesc::single(
                key.clone(),
                key,
                input,
                output,
                false,
            ));
        }
    }
    targets
}

#[no_mangle]
pub unsafe extern "C" fn q261_open(paths: *const c_char) -> *mut Bypass {
    let res = (|| -> Result<Bypass> {
        let paths: Vec<PathBuf> = serde_json::from_str(cstr_to_str(paths)?)?;
        let backend = CudaBackend::new(4 << 30)?;
        let targets = targets();
        let specs = paths
            .into_iter()
            .map(|p| AdapterHookSpec::new_bypass(p, 1.))
            .collect();
        let rt = AdapterHookRuntime::compile(&backend, specs, &targets)?.context("no adapters")?;
        if rt.num_matched_sites() != targets.len() {
            bail!(
                "matched {} of {} sites",
                rt.num_matched_sites(),
                targets.len()
            );
        }
        Ok(Bypass {
            rt,
            before: GpuEvent::new_on(&backend)?,
            after: GpuEvent::new_on(&backend)?,
            scratch: ManagedWorkspace::new(&backend),
            backend,
            grid: None,
            targets,
        })
    })();
    match res {
        Ok(b) => Box::into_raw(Box::new(b)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

fn status(r: Result<()>) -> i32 {
    match r {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn q261_configure(b: &mut Bypass, json: *const c_char) -> i32 {
    status((|| {
        let (h, w, masks, strengths): (usize, usize, Vec<RowMask>, Vec<f32>) =
            serde_json::from_str(cstr_to_str(json)?)?;
        if h == 0 || w == 0 || h > 512 || w > 512 || strengths.len() != b.rt.num_adapters() {
            bail!("invalid grid or strengths");
        }
        b.grid = None;
        b.rt.set_patch_grid(masks, h, w)?;
        b.rt.set_explicit_strengths(&strengths, 1, None)?;
        b.scratch.fit(b.rt.scratch_bytes_for_rows(h * w))?;
        b.grid = Some((h, w));
        Ok(())
    })())
}

#[no_mangle]
pub unsafe extern "C" fn q261_linear(
    b: &Bypass,
    site: usize,
    x: *const u16,
    y: *mut u16,
    seq: usize,
    start: usize,
    input: usize,
    output: usize,
    stream: *mut c_void,
) -> i32 {
    status((|| {
        let (h, w) = b.grid.context("unconfigured grid")?;
        let desc = b.targets.get(site).context("unknown projection")?;
        if input != desc.in_features
            || output != desc.total_out_features()
            || start > seq
            || h * w > seq - start
        {
            bail!("invalid image span or projection dimensions");
        }
        b.before.record(stream)?;
        b.before.wait_on(b.backend.compute_stream())?;
        let result = b.rt.exec_site_idx_bf16(
            site,
            x.add(start * input).cast(),
            y.add(start * output).cast(),
            b.scratch.as_ptr().cast_mut().cast(),
            1,
            h * w,
            b.rt.image_mask(h, w, 1, 1)?,
            false,
        );
        b.after.record(b.backend.compute_stream())?;
        b.after.wait_on(stream)?;
        result
    })())
}

#[no_mangle]
pub unsafe extern "C" fn q261_close(b: *mut Bypass) {
    let b = Box::from_raw(b);
    let _ = b.backend.sync_compute();
}
