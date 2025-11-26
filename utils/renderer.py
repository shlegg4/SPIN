import numpy as np
import cv2
import torch


class Renderer:
    """
    Very simple CPU renderer for SMPL meshes.

    - verts:   (N, 3) in world coordinates
    - cam_t:   (3,)  camera translation vector in world coordinates
    - camera model: pinhole with given focal length, principal point at center
    - faces:   (F, 3) triangle indices
    """

    def __init__(self, focal_length, img_w, img_h, faces):
        self.focal_length = float(focal_length)
        self.img_w = int(img_w)
        self.img_h = int(img_h)

        # faces should be numpy int32
        if isinstance(faces, torch.Tensor):
            faces = faces.cpu().numpy()
        self.faces = faces.astype(np.int32)

    def _to_numpy(self, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        return np.asarray(x)

    def _project(self, verts, cam_t):
        """
        verts: (N, 3) world-space vertices
        cam_t: (3,) camera translation
        Returns: (N, 2) pixel coordinates, (N,) depth
        """
        verts = self._to_numpy(verts).astype(np.float32)
        cam_t = self._to_numpy(cam_t).astype(np.float32).reshape(1, 3)

        # Transform to camera space: X_cam = X_world + t
        X = verts + cam_t  # (N, 3)

        # Avoid division by zero
        z = X[:, 2].copy()
        z[z < 1e-6] = 1e-6

        # Pinhole projection
        f = self.focal_length
        cx = self.img_w / 2.0
        cy = self.img_h / 2.0

        x = f * X[:, 0] / z + cx
        y = f * X[:, 1] / z + cy

        proj = np.stack([x, y], axis=-1)  # (N, 2)
        return proj, z

    def __call__(self, verts, cam_t, img, color=(0, 255, 0), alpha=0.7):
        """
        verts:  (N, 3) vertices
        cam_t:  (3,)   camera translation
        img:    (H, W, 3) RGB image in [0,1] or [0,255]

        Returns: overlaid RGB image in [0,1] float32
        """
        img = self._to_numpy(img).astype(np.float32)
        if img.max() > 1.5:
            img = img / 255.0

        H, W, _ = img.shape

        proj, depth = self._project(verts, cam_t)  # proj: (N,2), depth: (N,)

        # Clip projected positions
        proj[:, 0] = np.clip(proj[:, 0], 0, W - 1)
        proj[:, 1] = np.clip(proj[:, 1], 0, H - 1)

        # Prepare z-buffer and overlay
        zbuf = np.full((H, W), np.inf, dtype=np.float32)
        overlay = img.copy()

        # Back-to-front: sort faces by mean depth
        faces = self.faces
        face_depth = depth[faces].mean(axis=1)
        order = np.argsort(face_depth)[::-1]  # far -> near
        faces = faces[order]

        # Convert color to float in [0,1]
        if isinstance(color, tuple) or isinstance(color, list):
            col = np.array(color, dtype=np.float32) / 255.0
        else:
            col = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        for f in faces:
            pts = proj[f]  # (3, 2)
            pts_int = np.round(pts).astype(np.int32)

            # Skip degenerate triangles
            if np.unique(pts_int, axis=0).shape[0] < 3:
                continue

            # Compute mean depth
            tri_z = depth[f].mean()

            # Create a mask for the triangle
            tri_mask = np.zeros((H, W), dtype=np.uint8)
            cv2.fillConvexPoly(tri_mask, pts_int, 1)

            # For all pixels in this triangle, perform a simple z-test
            ys, xs = np.where(tri_mask > 0)
            # Update where this triangle is closer
            closer = tri_z < zbuf[ys, xs]
            if not np.any(closer):
                continue

            ys_closer = ys[closer]
            xs_closer = xs[closer]

            zbuf[ys_closer, xs_closer] = tri_z

            # Simple alpha blend the triangle color over the image
            overlay[ys_closer, xs_closer, :] = (
                (1.0 - alpha) * overlay[ys_closer, xs_closer, :]
                + alpha * col
            )

        return overlay
