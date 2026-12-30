"""Lightweight local HTTP policy server for JEPA Dots 2 LIBERO closed-loop evaluation.

Supports:
- EMA checkpoint weights (`--use_ema`, auto-enabled when EMA weights exist in checkpoint)
- Exact t-1 observation history when client sends `prev_agentview_b64`/`prev_wrist_b64`/`prev_state`
  (matches 20Hz training t_prev = t-1 even when replan_steps > 1!)
- Optional gripper binarization (`--binarize_gripper`) and RTC guidance (`--use_rtc`).
"""

import argparse
import base64
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.lerobot_v21_dataset import NormStats
from data.libero_hdf5_dataset import _preprocess_libero_img
from models.backbones import FrozenVJEPA21Backbone, WAMQwenLoRABackbone
from models.dots2 import Dots2Downstream


class Dots2LiberoPolicy:
    def __init__(
        self,
        ckpt_path: str,
        device: str = "cuda:0",
        num_euler_steps: int = 8,
        binarize_gripper: bool = False,
        use_rtc: bool = False,
        rtc_replan_steps: int = 4,
        rtc_max_guidance: float = 3.0,
        use_ema: bool = True,
    ):
        self.device = torch.device(device)
        self.num_euler_steps = num_euler_steps
        self.binarize_gripper = binarize_gripper
        self.use_rtc = use_rtc
        self.rtc_replan_steps = rtc_replan_steps
        self.rtc_max_guidance = rtc_max_guidance
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.norm_stats = NormStats.from_dict(ckpt["norm_stats"])
        cfg = ckpt.get("model_cfg", {"num_views": 2, "state_dim": 8, "action_dim": 7, "action_horizon": 8})

        self.vjepa = FrozenVJEPA21Backbone(dtype=torch.bfloat16).to(self.device).eval()
        self.vlm = WAMQwenLoRABackbone(lora_r=32, gradient_checkpointing=False, dtype=torch.bfloat16).to(self.device)
        self.downstream = Dots2Downstream(**cfg).to(self.device, dtype=torch.bfloat16)

        loaded_ema = False
        if use_ema and "ema_lora_state_dict" in ckpt and "ema_downstream_state_dict" in ckpt:
            lora_sd = ckpt["ema_lora_state_dict"]
            down_sd = ckpt["ema_downstream_state_dict"]
            loaded_ema = True
        else:
            lora_sd = ckpt["lora_state_dict"]
            down_sd = ckpt["downstream_state_dict"]

        vlm_params = dict(self.vlm.named_parameters())
        for k, v in lora_sd.items():
            vlm_params[k].data.copy_(v.to(device=self.device, dtype=vlm_params[k].dtype))
        self.downstream.load_state_dict(down_sd, strict=True)
        self.vlm.eval()
        self.downstream.eval()

        self.prev_feats = None
        self.prev_state = None
        self.prev_chunk_norm = None
        print(
            f"Loaded Dots2 LIBERO policy from {ckpt_path} (update={ckpt['update_step']}, "
            f"ema={loaded_ema}, binarize_gripper={binarize_gripper}, use_rtc={use_rtc})",
            flush=True,
        )

    def reset(self):
        self.prev_feats = None
        self.prev_state = None
        self.prev_chunk_norm = None

    @torch.inference_mode()
    def infer(
        self,
        agentview_u8: np.ndarray,
        wrist_u8: np.ndarray,
        state_8: np.ndarray,
        instruction: str,
        prev_agentview_u8: np.ndarray | None = None,
        prev_wrist_u8: np.ndarray | None = None,
        prev_state_8: np.ndarray | None = None,
    ) -> np.ndarray:
        img_cur = np.stack(
            [_preprocess_libero_img(agentview_u8, 384), _preprocess_libero_img(wrist_u8, 384)],
            axis=0,
        )  # [2, 3, 384, 384]
        img_t = torch.from_numpy(img_cur).unsqueeze(0).to(self.device, dtype=torch.bfloat16)
        st_norm = self.norm_stats.normalize_state(state_8.astype(np.float32))
        st_t = torch.from_numpy(st_norm).unsqueeze(0).to(self.device, dtype=torch.bfloat16)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if prev_agentview_u8 is not None and prev_wrist_u8 is not None and prev_state_8 is not None:
                img_prev = np.stack(
                    [_preprocess_libero_img(prev_agentview_u8, 384), _preprocess_libero_img(prev_wrist_u8, 384)],
                    axis=0,
                )
                img_prev_t = torch.from_numpy(img_prev).unsqueeze(0).to(self.device, dtype=torch.bfloat16)
                pair = torch.cat([img_prev_t, img_t], dim=0)  # [2, 2, 3, 384, 384]
                b17_p, b23_p = self.vjepa(pair)
                b17_prev, b17_cur = b17_p[0:1], b17_p[1:2]
                b23_prev, b23_cur = b23_p[0:1], b23_p[1:2]
                st_prev_norm = self.norm_stats.normalize_state(prev_state_8.astype(np.float32))
                st_prev = torch.from_numpy(st_prev_norm).unsqueeze(0).to(self.device, dtype=torch.bfloat16)
            else:
                b17_cur, b23_cur = self.vjepa(img_t)
                if self.prev_feats is None:
                    b17_prev, b23_prev = b17_cur, b23_cur
                    st_prev = st_t
                else:
                    b17_prev, b23_prev = self.prev_feats
                    st_prev = self.prev_state

            inst_hidden, inst_mask = self.vlm.encode_instruction_with_vision(b23_cur, [instruction])
            ctx = self.downstream.build_context(
                b17_prev, b23_prev, b17_cur, b23_cur, st_prev, st_t, inst_hidden, inst_mask=inst_mask
            )
            if self.use_rtc and self.prev_chunk_norm is not None:
                H_a = self.downstream.action_horizon
                rem = max(0, H_a - self.rtc_replan_steps)
                prev_shifted = torch.zeros_like(self.prev_chunk_norm)
                weights = torch.zeros((1, H_a, 1), device=self.device, dtype=torch.float32)
                if rem > 0:
                    prev_shifted[:, :rem, :] = self.prev_chunk_norm[:, self.rtc_replan_steps :, :]
                    weights[0, :rem, 0] = torch.linspace(1.0, 0.25, rem, device=self.device)
                pred_norm = self.downstream.sample_actions_euler_rtc(
                    ctx["H"], ctx["G"],
                    previous=prev_shifted, weights=weights,
                    max_guidance=self.rtc_max_guidance, num_steps=self.num_euler_steps,
                )
            else:
                pred_norm = self.downstream.sample_actions_euler(ctx["H"], ctx["G"], num_steps=self.num_euler_steps)

        self.prev_feats = (b17_cur, b23_cur)
        self.prev_state = st_t
        self.prev_chunk_norm = pred_norm.detach()

        actions = self.norm_stats.denormalize_action(pred_norm[0].float().cpu().numpy())  # [8, 7]
        if self.binarize_gripper:
            actions[:, 6] = np.where(actions[:, 6] >= 0.0, 1.0, -1.0)
        return actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--euler_steps", type=int, default=8)
    parser.add_argument("--binarize_gripper", action="store_true", default=False)
    parser.add_argument("--use_rtc", action="store_true", default=False)
    parser.add_argument("--rtc_replan_steps", type=int, default=4)
    parser.add_argument("--rtc_max_guidance", type=float, default=3.0)
    parser.add_argument("--no_ema", action="store_true", default=False)
    args = parser.parse_args()

    policy = Dots2LiberoPolicy(
        args.ckpt,
        num_euler_steps=args.euler_steps,
        binarize_gripper=args.binarize_gripper,
        use_rtc=args.use_rtc,
        rtc_replan_steps=args.rtc_replan_steps,
        rtc_max_guidance=args.rtc_max_guidance,
        use_ema=not args.no_ema,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *a):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if self.path == "/reset":
                policy.reset()
                resp = {"ok": True}
            elif self.path == "/infer":
                h, w = body["h"], body["w"]
                ag = np.frombuffer(base64.b64decode(body["agentview_b64"]), dtype=np.uint8).reshape(h, w, 3)
                wr = np.frombuffer(base64.b64decode(body["wrist_b64"]), dtype=np.uint8).reshape(h, w, 3)
                st = np.array(body["state"], dtype=np.float32)
                prev_ag = (
                    np.frombuffer(base64.b64decode(body["prev_agentview_b64"]), dtype=np.uint8).reshape(h, w, 3)
                    if "prev_agentview_b64" in body else None
                )
                prev_wr = (
                    np.frombuffer(base64.b64decode(body["prev_wrist_b64"]), dtype=np.uint8).reshape(h, w, 3)
                    if "prev_wrist_b64" in body else None
                )
                prev_st = np.array(body["prev_state"], dtype=np.float32) if "prev_state" in body else None
                actions = policy.infer(ag, wr, st, body["instruction"], prev_ag, prev_wr, prev_st)
                resp = {"actions": actions.tolist()}
            else:
                self.send_response(404)
                self.end_headers()
                return
            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    server = HTTPServer((args.host, args.port), Handler)
    print(f"Dots2 LIBERO Policy Server listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
