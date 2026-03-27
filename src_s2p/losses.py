import itertools
import math

import torch
import torch.nn as nn

import pose_estimation


class MSE(nn.Module):
    def __init__(self, ignore=None):
        super().__init__()

        self.mse = torch.nn.MSELoss(reduction="none")
        self.ignore = ignore if ignore is not None else []

    def forward(self, y_pred, y_data):
        loss = self.mse(y_pred, y_data)

        if len(self.ignore) > 0:
            loss[self.ignore] *= 0

        return loss.sum() / (len(loss) - len(self.ignore))


class Parallel(nn.Module):
    def __init__(self, skeleton, ignore=None, ground_parallel=None):
        super().__init__()

        self.skeleton = skeleton
        if ignore is not None:
            self.ignore = set(ignore)
        else:
            self.ignore = set()

        self.ground_parallel = ground_parallel if ground_parallel is not None else []
        self.parallel_in_3d = []

        # 視点角度（ラジアン）。Noneなら正射影（角度最適化なし）
        self.angle = None
        self.azimuth = None
        self.focal_length = None  # Noneなら正射影、値があれば透視投影

        self.cos = None
        
        # 信頼度スコア（HRNetから取得）。Noneなら全関節を等しい重みで扱う
        self.confidence = None
        # カメラ距離（Noneなら正射影）
        self.camera_distance = None

    def get_R(self):
        """現在のangle(elevation)とazimuthから合成回転行列を返す。
        R = R_x(elevation) @ R_y(azimuth)
        """
        if self.angle is None:
            return None
        a = self.angle
        R_x = torch.stack([
            torch.stack([a.new_ones(()), a.new_zeros(()), a.new_zeros(())]),
            torch.stack([a.new_zeros(()), torch.cos(a), torch.sin(a)]),
            torch.stack([a.new_zeros(()), -torch.sin(a), torch.cos(a)]),
        ])
        if self.azimuth is not None:
            b = self.azimuth
            R_y = torch.stack([
                torch.stack([ torch.cos(b), b.new_zeros(()), torch.sin(b)]),
                torch.stack([b.new_zeros(()), b.new_ones(()), b.new_zeros(())]),
                torch.stack([-torch.sin(b), b.new_zeros(()), torch.cos(b)]),
            ])
            return R_x @ R_y
        else:
            return R_x

    def forward(self, y_pred3d, y_data, z, spine_j, writer=None, global_step=0):
        # R = self.get_R()
        # if R is not None:
        #     rotated = y_pred3d @ R.T
        # else:
        #     rotated = y_pred3d

        # if self.camera_distance is not None:
        #     # 透視投影: カメラ距離に基づくスケーリング
        #     depth = rotated[:, 2]  # Z軸が奥行き
        #     depth_normalized = depth - depth.mean()  # 正規化
        #     d = torch.abs(self.camera_distance) + 1.0  # 距離（正の値を保証）
        #     # 透視投影スケール: 近いほど大きく、遠いほど小さく
        #     perspective_scale = d / (d + depth_normalized)
        #     y_pred_base = rotated[:, [0, 1]]  # X, Yを2D座標に
        #     center = y_pred_base.mean(dim=0, keepdim=True)
        #     y_pred = center + (y_pred_base - center) * perspective_scale.unsqueeze(1)
        # elif self.focal_length is not None:
        #     # 既存の focal_length 実装（後方互換性）
        #     depth = rotated[:, 1]
        #     depth_centered = depth - depth.mean()
        #     f = torch.abs(self.focal_length) + 1.0
        #     depth_scale = f / (f + depth_centered)
        #     y_pred_base = rotated[:, [0, 2]]
        #     center = y_pred_base.mean(dim=0, keepdim=True)
        #     y_pred = center + (y_pred_base - center) * depth_scale.unsqueeze(1)
        # else:
        #     y_pred = rotated[:, :2]

        y_pred = y_pred3d[:, :2]
    
        rleg, lleg = spine_j

        Lcon2d = Lcount = 0
        if hasattr(self, "contact_2d"):
            for c2d in self.contact_2d:
                for (
                    (src_1, dst_1, t_1),
                    (src_2, dst_2, t_2),
                ) in itertools.combinations(c2d, 2):

                    a_1 = torch.lerp(y_data[src_1], y_data[dst_1], t_1)
                    a_2 = torch.lerp(y_data[src_2], y_data[dst_2], t_2)
                    a = a_2 - a_1

                    b_1 = torch.lerp(y_pred[src_1], y_pred[dst_1], t_1)
                    b_2 = torch.lerp(y_pred[src_2], y_pred[dst_2], t_2)
                    b = b_2 - b_1

                    lcon2d = ((a - b) ** 2).sum()
                    Lcon2d = Lcon2d + lcon2d
                    Lcount += 1

        if Lcount > 0:
            Lcon2d = Lcon2d / Lcount

        Ltan = Lpar = Lcos = Lcount = 0
        Lspine = 0
        for i, bone in enumerate(self.skeleton):
            if bone in self.ignore:
                continue

            src, dst = bone
            
            # 信頼度による重み付け（両端の関節の積）
            # 閾値以下の信頼度を持つ関節はlossから除外
            if self.confidence is not None:
                conf_src = self.confidence[src].item()
                conf_dst = self.confidence[dst].item()
                if conf_src < 0.3 or conf_dst < 0.3:
                    weight = 0.0  # 完全除外
                else:
                    weight = conf_src * conf_dst
            else:
                weight = 1.0

            b = y_data[dst] - y_data[src]
            t = nn.functional.normalize(b, dim=0)
            n = torch.stack([-t[1], t[0]])

            if src == 10 and dst == 11:  # right leg
                a = rleg
            elif src == 13 and dst == 14:  # left leg
                a = lleg
            else:
                a = y_pred[dst] - y_pred[src]

            bone_name = f"{pose_estimation.KPS[src]}_{pose_estimation.KPS[dst]}"
            c = a - b
            lcos_loc = ltan_loc = lpar_loc = 0
            if self.cos is not None:
                if bone not in [
                    (1, 2),  # Neck + Right Shoulder
                    (1, 5),  # Neck + Left Shoulder
                    (9, 10),  # Hips + Right Upper Leg
                    (9, 13),  # Hips + Left Upper Leg
                ]:
                    a = y_pred[dst] - y_pred[src]
                    l2d = torch.norm(a, dim=0)
                    l3d = torch.norm(y_pred3d[dst] - y_pred3d[src], dim=0)
                    lcos = self.cos[i]

                    lcos_loc = weight * (l2d / l3d - lcos) ** 2
                    Lcos = Lcos + lcos_loc
                    lpar_loc = weight * ((a / l2d) * n).sum() ** 2
                    Lpar = Lpar + lpar_loc
            else:
                ltan_loc = weight * ((c * t).sum()) ** 2
                Ltan = Ltan + ltan_loc
                lpar_loc = weight * (c * n).sum() ** 2
                Lpar = Lpar + lpar_loc

            if writer is not None:
                writer.add_scalar(f"tan/{bone_name}", ltan_loc, global_step=global_step)
                writer.add_scalar(f"cos/{bone_name}", lcos_loc, global_step=global_step)
                writer.add_scalar(f"par/{bone_name}", lpar_loc, global_step=global_step)
                # 信頼度の重みもログ出力
                writer.add_scalar(f"conf_weight/{bone_name}", weight, global_step=global_step)

            Lcount += 1

        if Lcount > 0:
            Ltan = Ltan / Lcount
            Lcos = Lcos / Lcount
            Lpar = Lpar / Lcount
            Lspine = Lspine / Lcount

        Lgr = Lcount = 0
        for (src, dst), value in self.ground_parallel:
            bone = y_pred[dst] - y_pred[src]
            bone = nn.functional.normalize(bone, dim=0)
            l = (torch.abs(bone[0]) - value) ** 2

            Lgr = Lgr + l
            Lcount += 1

        if Lcount > 0:
            Lgr = Lgr / Lcount

        Lstraight3d = Lcount = 0
        for (i, j), (k, l) in self.parallel_in_3d:
            a = z[j] - z[i]
            a = nn.functional.normalize(a, dim=0)
            b = z[l] - z[k]
            b = nn.functional.normalize(b, dim=0)
            lo = (((a * b).sum() - 1) ** 2).sum()
            Lstraight3d = Lstraight3d + lo
            Lcount += 1

            b = y_data[1] - y_data[8]
            b = nn.functional.normalize(b, dim=0)

        if Lcount > 0:
            Lstraight3d = Lstraight3d / Lcount
        # camera_distanceのログ出力
        if writer is not None and self.camera_distance is not None:
            writer.add_scalar("viewpoint/camera_distance", self.camera_distance.item(), global_step=global_step)
        return Ltan, Lcos, Lpar, Lspine, Lgr, Lstraight3d, Lcon2d


class MimickedSelfContactLoss(nn.Module):
    def __init__(self, geodesics_mask):
        super().__init__()
        """
        Loss that lets vertices in contact on presented mesh attract vertices that are close.
        """
        # geodesic distance mask
        self.register_buffer("geomask", geodesics_mask)

    def forward(
        self,
        presented_contact,
        vertices,
        v2v=None,
        contact_mode="dist_tanh",
        contact_thresh=1,
    ):

        contactloss = 0.0

        if v2v is None:
            # compute pairwise distances
            verts = vertices.contiguous()
            nv = verts.shape[1]
            v2v = verts.squeeze().unsqueeze(1).expand(
                nv, nv, 3
            ) - verts.squeeze().unsqueeze(0).expand(nv, nv, 3)
            v2v = torch.norm(v2v, 2, 2)

        # loss for self-contact from mimic'ed pose
        if len(presented_contact) > 0:
            # without geodesic distance mask, compute distances
            # between each pair of verts in contact
            with torch.no_grad():
                cvertstobody = v2v[presented_contact, :]
                cvertstobody = cvertstobody[:, presented_contact]
                maskgeo = self.geomask[presented_contact, :]
                maskgeo = maskgeo[:, presented_contact]
                weights = torch.ones_like(cvertstobody).to(verts.device)
                weights[~maskgeo] = float("inf")
                min_idx = torch.min((cvertstobody + 1) * weights, 1)[1]
                min_idx = presented_contact[min_idx.cpu().numpy()]

            v2v_min = v2v[presented_contact, min_idx]

            # tanh will not pull vertices that are ~more than contact_thres far apart
            if contact_mode == "dist_tanh":
                contactloss = contact_thresh * torch.tanh(v2v_min / contact_thresh)
                contactloss = contactloss.mean()
            else:
                contactloss = v2v_min.mean()

        return contactloss