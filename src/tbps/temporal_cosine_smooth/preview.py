"""Native-resolution preview comparing Clean, Standard Baseline R10, and Smooth-Cosine R10 (without 8-bit feedback)."""
import io
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from tbps.artifacts import ArtifactStore, FileRef, checked, json_bytes, read_json, sha_file
from tbps.alternating.contracts import require
from tbps.alternating.native_sources import native_session
from tbps.alternating.parents import no_optimizer_steps
from .generator import build_generator
from .settings import SmoothSettings
from .sources import preflight


def _rgb8(tensor):
    return tensor[0].permute(1, 2, 0).double().mul(255.0).round().clamp(0, 255).byte().numpy()


def _channel_corr(a, b):
    x = a.reshape(-1, 3).astype(np.float64)
    y = b.reshape(-1, 3).astype(np.float64)
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    denom = np.sqrt((x * x).sum(axis=0) * (y * y).sum(axis=0))
    valid = denom > 0
    if not valid.any():
        return None
    return float(((x * y).sum(axis=0)[valid] / denom[valid]).mean())


def compute_delta_stats(clean_cpu, adv_cpu):
    diff = (adv_cpu.double() - clean_cpu.double()).numpy()[0].transpose(1, 2, 0)
    dx = np.abs(diff[:, 1:] - diff[:, :-1]).mean() * 255.0
    dy = np.abs(diff[1:, :] - diff[:-1, :]).mean() * 255.0
    return {
        "max_linf": float(np.abs(diff).max()),
        "mae_rgb_levels": float(np.abs(diff).mean() * 255.0),
        "tv_l1_levels": float(0.5 * (dx + dy)),
        "corr_lag1_x": _channel_corr(diff[:, :-1], diff[:, 1:]),
        "corr_lag1_y": _channel_corr(diff[:-1, :], diff[1:, :]),
        "corr_lag8_x": _channel_corr(diff[:, :-8], diff[:, 8:]),
        "corr_lag8_y": _channel_corr(diff[:-8, :], diff[8:, :]),
        "changed_channel_fraction_8bit": float((_rgb8(clean_cpu) != _rgb8(adv_cpu)).mean()),
    }


def _png_bytes(rgb_uint8):
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8).save(buf, format="PNG")
    return buf.getvalue()


def _comparison_png_bytes(ident, clean, columns, metrics):
    h, w = clean.shape[-2:]
    cell_w = max(w, 175)
    gap, top, header, footer = 12, 30, 28, 42
    canvas = Image.new("RGB", (gap + len(columns) * (cell_w + gap),
                               top + 2 * (header + h + footer)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 8), ident.encode("latin-1", errors="replace").decode("latin-1"), fill="black")
    for col, (label, img, delta) in enumerate(columns):
        left = gap + col * (cell_w + gap)
        img_left = left + (cell_w - w) // 2
        draw.text((left, top + 5), label, fill="black")
        canvas.paste(Image.fromarray(_rgb8(img)), (img_left, top + header))
        if label in metrics:
            m = metrics[label]
            draw.text((left, top + header + h + 4),
                      f"MAE {m['mae_rgb_levels']:.3f} TV {m['tv_l1_levels']:.3f}", fill="black")
            c1x = "nan" if m["corr_lag1_x"] is None else f"{m['corr_lag1_x']:.3f}"
            c8x = "nan" if m["corr_lag8_x"] is None else f"{m['corr_lag8_x']:.3f}"
            draw.text((left, top + header + h + 18), f"c1x {c1x} c8x {c8x}", fill="black")
        second_top = top + header + h + footer
        draw.text((left, second_top + 4), "RGB delta x8 (gray=0)", fill="black")
        canvas.paste(Image.fromarray(_rgb8((0.5 + 8.0 * delta).clamp(0.0, 1.0))), (img_left, second_top + header))
    return _png_bytes(np.array(canvas))


@torch.inference_mode()
def render_preview(samples, models, output_root, *, generate_once, output_base):
    store = ArtifactStore(output_root, new_base=output_base)
    manifest = {"schema": "smooth-cosine-preview-1", "delta_display_gain": 8,
                "zero_delta_rgb": 0.5, "samples": []}
    for idx, sample in enumerate(samples):
        clean = sample["pixels"].detach().cpu().clone()
        ident = sample["id"]
        files = {"clean.png": _png_bytes(_rgb8(clean))}
        columns = [("Clean", clean, torch.zeros_like(clean))]
        metrics = {}
        archive = {"clean": clean}
        for label, model in models:
            dev = next(model.parameters()).device
            out = generate_once(model, clean.to(dev))
            adv = out["adversarial"].detach().cpu().clone()
            delta = out["effective_delta"].detach().cpu().clone()
            require(torch.equal(delta, adv - clean), "effective_delta mismatch")
            require(float((adv.double() - clean.double()).abs().max()) <= 8 / 255, "preview budget violated")
            stats = compute_delta_stats(clean, adv)
            metrics[label] = stats
            archive[label] = {"adversarial": adv, "effective_delta": delta}
            files[f"{label}.png"] = _png_bytes(_rgb8(adv))
            files[f"{label}_delta_x8.png"] = _png_bytes(_rgb8((0.5 + 8.0 * delta).clamp(0.0, 1.0)))
            columns.append((label, adv, delta))
        buf = io.BytesIO()
        torch.save(archive, buf)
        files["pixels.pt"] = buf.getvalue()
        files["metrics.json"] = json_bytes({"id": ident, "metrics": metrics})
        files["comparison.png"] = _comparison_png_bytes(ident, clean, columns, metrics)
        store.publish(f"sample_{idx:03d}", files, {"id": ident})
        manifest["samples"].append({"id": ident, "metrics": metrics})
    store.publish("completed", {"preview_manifest.json": json_bytes(manifest)}, {"samples": len(samples)})
    return manifest


def preview(path, round_index=10, *, allow=False):
    require(allow, "explicit GPU preview authorization required")
    f, c, b, gate, _ = preflight(path, "test")
    proof = read_json(Path(f["audits"]["train"]) / f"round_{round_index:02d}/completed/report.json")
    require(proof["status"] == "GH_TEMPORAL_COSINE_SMOOTH_AUG_TRAIN_CPU_AUDIT_PASS"
            and proof["configuration_sha256"] == sha_file(path),
            "matching smooth training CPU audit required")
    cp = ArtifactStore(Path(f["outputs"]["train"]) / "checkpoints", new_base=f["output_base"])
    cp.verify(f"round_{round_index:02d}")
    weight = torch.load(cp.root / f"round_{round_index:02d}/G.pt", map_location="cpu", weights_only=False)
    require(weight["schema"] == "gh-temporal-cosine-smooth-aug5-eval-weight-1"
            and weight["round"] == round_index and weight["model"] == "G"
            and weight["configuration_sha256"] == sha_file(path),
            "exact smooth G checkpoint required")
    ref = FileRef(**f["preview"]["baseline_G10"])
    checked(ref)
    std_ckpt = torch.load(ref.path, map_location="cpu", weights_only=False)
    require(std_ckpt["round"] == 10 and std_ckpt["model"] == "G", "standard baseline R10 G identity")
    arch = read_json(f["fixed_resources"]["G_original_config"]["path"])["architecture"]
    smooth = SmoothSettings.from_dict(f["smooth_control"])
    annotations = json.loads(Path(c["prototype"]["annotation"]).read_text(encoding="utf-8"))
    with native_session(c, reuse=b.modules) as session:
        factory = session.import_module("image_only_generator").ImageOnlyGenerator
        base_g = factory(**arch)
        std_g = factory(**arch)
        std_g.load_state_dict(std_ckpt["state_dict"], strict=True)
        smooth_g = build_generator(base_g, smooth)
        smooth_g.load_state_dict(weight["state_dict"], strict=True)
        samples = []
        for idx in f["preview"]["rows"]:
            row = annotations[idx]
            require(row["split"] == "test", "fixed preview Test only; no training use")
            src = Path(c["prototype"]["image_root"]) / row["file_path"]
            with Image.open(src) as image:
                pixels = session.import_module("irra_image_adapter").pixels_from_pil(image).unsqueeze(0)
            samples.append({"id": f"cuhk:{idx}:0", "pixels": pixels})
        gate.initialize_cuda()
        from tbps.models.irra import fp32_runtime
        with fp32_runtime(), no_optimizer_steps(), torch.no_grad():
            std_g = std_g.to("cuda:0").eval().requires_grad_(False)
            smooth_g = smooth_g.to("cuda:0").eval().requires_grad_(False)
            out_dir = Path(f["output_base"]) / f"preview_round_{round_index:02d}"
            report = render_preview(
                samples,
                [("Standard_R10", std_g), (f"Smooth_Cosine_R{round_index:02d}", smooth_g)],
                out_dir,
                generate_once=session.import_module("inference_once").generate_once,
                output_base=f["output_base"],
            )
    return {
        "status": "GH_TEMPORAL_COSINE_SMOOTH_PREVIEW_GENERATED",
        "round": round_index,
        "configuration_sha256": sha_file(path),
        "output": str(out_dir),
        "preview": report,
    }
