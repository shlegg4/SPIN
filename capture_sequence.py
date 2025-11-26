"""
capture_sequence.py

Capture 30 frames at ~1 FPS from the webcam, run SPIN/SMPL on each,
and save:
  - per-frame SMPL mesh as OBJ
  - per-frame rendered overlay (if Renderer is available)

Usage:
  python capture_sequence.py \
      --checkpoint data/model_checkpoint.pt \
      --output_dir outputs_seq

Make sure:
  - You are in the SPIN repo root
  - The 'spin' conda env is active
  - SMPL_NEUTRAL.pkl is in data/smpl/
"""

import os
import time
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.transforms import Normalize

from models import hmr, SMPL
from utils.imutils import crop

# Renderer is optional (your simple OpenCV one or original pyrender-based)
try:
    from utils.renderer import Renderer
    HAS_RENDERER = True
except Exception as e:
    print(f"[SPIN] Renderer disabled (renderer import failed): {e}")
    Renderer = None
    HAS_RENDERER = False

import config
import constants


def process_frame(frame_bgr, input_res=224):
    """
    Preprocess a raw BGR frame from OpenCV for SPIN.

    Assumes the person is roughly centered in the frame.
    """
    normalize_img = Normalize(mean=constants.IMG_NORM_MEAN,
                              std=constants.IMG_NORM_STD)

    # Convert BGR -> RGB
    img = frame_bgr[:, :, ::-1].copy()

    # Center crop to square based on max(height, width)
    height, width = img.shape[0], img.shape[1]
    center = np.array([width // 2, height // 2])
    scale = max(height, width) / 200.0

    img = crop(img, center, scale, (input_res, input_res))
    img = img.astype(np.float32) / 255.0
    img_t = torch.from_numpy(img).permute(2, 0, 1)  # (3, H, W)
    norm_img = normalize_img(img_t.clone())[None]   # (1, 3, H, W)

    return img_t, norm_img


def save_obj(path, verts, faces):
    """
    Save SMPL mesh as a simple OBJ file.

    verts: (N, 3) numpy array
    faces: (F, 3) numpy or torch, 0-based indices
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(faces, torch.Tensor):
        faces = faces.cpu().numpy()
    if isinstance(verts, torch.Tensor):
        verts = verts.cpu().numpy()

    faces = faces.astype(np.int32)

    with open(path, "w") as f:
        # vertices
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        # faces (OBJ is 1-based)
        for tri in faces:
            f.write(f"f {tri[0] + 1} {tri[1] + 1} {tri[2] + 1}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Path to pretrained SPIN checkpoint (model_checkpoint.pt)")
    parser.add_argument("--output_dir", type=str, default="outputs_seq",
                        help="Directory to save OBJ and PNG outputs")
    parser.add_argument("--num_frames", type=int, default=30,
                        help="Number of frames to capture")
    parser.add_argument("--fps", type=float, default=1.0,
                        help="Capture rate (frames per second)")
    parser.add_argument("--camera", type=int, default=0,
                        help="OpenCV camera index (default 0)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"[capture_sequence] Using device: {device}")

    # Load SPIN HMR model
    print("[capture_sequence] Loading HMR model...")
    model = hmr(config.SMPL_MEAN_PARAMS).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"], strict=False)
    model.eval()

    # Load SMPL model
    print("[capture_sequence] Loading SMPL model...")
    smpl = SMPL(config.SMPL_MODEL_DIR,
                batch_size=1,
                create_transl=False).to(device)

    # Optional renderer
    renderer = None
    if HAS_RENDERER:
        renderer = Renderer(
            focal_length=constants.FOCAL_LENGTH,
            img_w=constants.IMG_RES,
            img_h=constants.IMG_RES,
            faces=smpl.faces,
        )
        print("[capture_sequence] Renderer enabled.")
    else:
        print("[capture_sequence] Renderer not available, will only save OBJ meshes.")

    # Set up camera
    print(f"[capture_sequence] Opening camera index {args.camera}...")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    # Try to set a reasonable resolution (optional)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    interval = 1.0 / max(args.fps, 1e-6)
    num_frames = args.num_frames

    print(f"[capture_sequence] Capturing {num_frames} frames at ~{args.fps} FPS")

    with torch.no_grad():
        for i in range(num_frames):
            t_start = time.time()
            ret, frame = cap.read()
            if not ret:
                print(f"[capture_sequence] Frame grab failed at index {i}, stopping.")
                break

            # Preprocess frame
            img_t, norm_img = process_frame(frame, input_res=constants.IMG_RES)

            # Run SPIN
            pred_rotmat, pred_betas, pred_camera = model(norm_img.to(device))

            # SMPL forward (pose2rot=False because hmr outputs rotation matrices)
            pred_output = smpl(
                betas=pred_betas,
                body_pose=pred_rotmat[:, 1:],
                global_orient=pred_rotmat[:, 0].unsqueeze(1),
                pose2rot=False,
            )
            pred_vertices = pred_output.vertices  # (1, 6890, 3)

            # Camera translation as in the original demo
            camera_translation = torch.stack(
                [
                    pred_camera[:, 1],
                    pred_camera[:, 2],
                    2 * constants.FOCAL_LENGTH
                    / (constants.IMG_RES * pred_camera[:, 0] + 1e-9),
                ],
                dim=-1,
            )
            verts_np = pred_vertices[0].cpu().numpy()
            cam_t_np = camera_translation[0].cpu().numpy()

            # Save OBJ
            obj_path = output_dir / f"frame_{i:03d}.obj"
            save_obj(obj_path, verts_np, smpl.faces)
            print(f"[capture_sequence] Saved OBJ: {obj_path}")

            # Optional: render overlay and side view
            if renderer is not None:
                # original RGB crop used as background
                img_rgb = img_t.permute(1, 2, 0).cpu().numpy()  # (H,W,3), [0,1]

                img_shape = renderer(verts_np, cam_t_np, img_rgb)

                # Side view: rotate around Y
                aroundy = cv2.Rodrigues(np.array([0, np.radians(90.0), 0]))[0]
                center = verts_np.mean(axis=0)
                rot_vertices = np.dot((verts_np - center), aroundy) + center
                img_shape_side = renderer(rot_vertices, cam_t_np, np.ones_like(img_rgb))

                # Save overlays (converted to BGR, 0–255)
                out_img_path = output_dir / f"frame_{i:03d}_shape.png"
                out_side_path = output_dir / f"frame_{i:03d}_shape_side.png"
                cv2.imwrite(str(out_img_path),
                            (img_shape[:, :, ::-1] * 255.0).astype(np.uint8))
                cv2.imwrite(str(out_side_path),
                            (img_shape_side[:, :, ::-1] * 255.0).astype(np.uint8))

                # Save raw images too for reference
                out_raw_path = output_dir / f"frame_{i:03d}_raw.png"
                cv2.imwrite(str(out_raw_path),
                            (img_rgb[:, :, ::-1] * 255.0).astype(np.uint8))

                print(f"[capture_sequence] Saved overlays: {out_img_path}, {out_side_path}")

            # Wait to achieve ~1 FPS
            elapsed = time.time() - t_start
            to_sleep = interval - elapsed
            if to_sleep > 0:
                time.sleep(to_sleep)

    cap.release()
    print("[capture_sequence] Done.")


if __name__ == "__main__":
    main()
