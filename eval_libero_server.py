"""Lightweight local HTTP policy server for JEPA Dots 2 LIBERO closed-loop evaluation.

Runs in the `lerobot` conda env (GPU) and serves `/reset` and `/infer` over 127.0.0.1
so the lightweight `libero_sim/.venv` EGL client can run closed-loop rollouts.
"""

import argparse
import base64
from collections import deque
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
        history_lag: int = 1,
    ):
        self.device = torch.device(device)
        self.num_euler_steps = num_euler_steps
        self.binarize_gripper = binarize_gripper
        self.use_rtc = use_rtc
        self.rtc_replan_steps = rtc_replan_steps
        self.rtc_max_guidance = rtc_max_guidance
        self.history_lag = max(1, int(history_lag))
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.norm_stats = NormStats.from_dict(ckpt["norm_stats"])
        cfg = ckpt.get("model_cfg", {"num_views": 2, "state_dim": 8, "action_dim": 7, "action_horizon": 8})

        self.vjepa = FrozenVJEPA21Backbone(dtype=torch.bfloat16).to(self.device).eval()
        self.vlm = WAMQwenLoRABackbone(lora_r=32, gradient_checkpointing=False, dtype=torch.bfloat16).to(self.device)
        self.downstream = Dots2Downstream(**cfg).to(self.device, dtype=torch.bfloat16)

        vlm_params = dict(self.vlm.named_parameters())
        for k, v in ckpt["lora_state_dict"].items():
            vlm_params[k].data.copy_(v.to(device=self.device, dtype=vlm_params[k].dtype))
        self.downstream.load_state_dict(ckpt["downstream_state_dict"], strict=True)
        self.vlm.eval()
        self.downstream.eval()

        self.history: deque = deque(maxlen=self.history_lag)
        self.prev_chunk_norm = None
        print(
            f"Loaded Dots2 LIBERO policy from {ckpt_path} (update={ckpt['update_step']}, "
            f"binarize_gripper={binarize_gripper}, use_rtc={use_rtc}, history_lag={self.history_lag})",
            flush=True,
        )

    def reset(self):
        self.history.clear()
        self.prev_chunk_norm = None

    @torch.no_grad()
    def infer(self, agentview_u8: np.ndarray, wrist_u8: np.ndarray, state_8: np.ndarray, instruction: str) -> np.ndarray:
        """Note: agentview_u8 & wrist_u8 are raw OpenGL images (will be rotated 180 deg inside _preprocess_libero_img)."""
        img_cur = np.stack(
            [
                _preprocess_libero_img(agentview_u8, 384),
                _preprocess_libero_img(wrist_u8, 384),
            ],
            axis=0,
        )  # [2, 3, 384, 384]
        img_t = torch.from_numpy(img_cur).unsqueeze(0).to(self.device, dtype=torch.bfloat16)
        st_norm = self.norm_stats.normalize_state(state_8.astype(np.float32))
        st_t = torch.from_numpy(st_norm).unsqueeze(0).to(self.device, dtype=torch.bfloat16)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            b17_cur, b23_cur = self.vjepa(img_t)
            if len(self.history) == 0:
                b17_prev, b23_prev = b17_cur, b23_cur
                st_prev = st_t
            else:
                b17_prev, b23_prev, st_prev = self.history[0]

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
                    # Linearly decaying guidance weights over the remaining overlap
                    weights[0, :rem, 0] = torch.linspace(1.0, 0.25, rem, device=self.device)
                pred_norm = self.downstream.sample_actions_euler_rtc(
                    ctx["H"],
                    ctx["G"],
                    previous=prev_shifted,
                    weights=weights,
                    max_guidance=self.rtc_max_guidance,
                    num_steps=self.num_euler_steps,
                )
            else:
                pred_norm = self.downstream.sample_actions_euler(ctx["H"], ctx["G"], num_steps=self.num_euler_steps)

        self.history.append((b17_cur, b23_cur, st_t))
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
    parser.add_argument("--history_lag", type=int, default=1, help="Number of /infer calls back for t_prev (e.g. 2 when replan_steps=2 and window_dt=4)")
    args = parser.parse_args()

    policy = Dots2LiberoPolicy(
        args.ckpt,
        num_euler_steps=args.euler_steps,
        binarize_gripper=args.binarize_gripper,
        use_rtc=args.use_rtc,
        rtc_replan_steps=args.rtc_replan_steps,
        rtc_max_guidance=args.rtc_max_guidance,
        history_lag=args.history_lag,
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
                actions = policy.infer(ag, wr, st, body["instruction"])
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
