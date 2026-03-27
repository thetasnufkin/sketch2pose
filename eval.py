import sys, pickle, numpy as np, torch, cv2
sys.path.insert(0, 'src_s2p')
import pose_estimation, pose, spin

model_pose = cv2.dnn.readNetFromONNX('models/hrn_w48_384x288.onnx')
smpl = spin.SMPLX('models/smplx', batch_size=1, create_transl=False, use_pca=False, flat_hand_mean=False, gender='neutral')
smpl.to('cuda')
selector = pose.get_selector()

img_name = sys.argv[1] if len(sys.argv) > 1 else 'bird'
result_names = sys.argv[2:] if len(sys.argv) > 2 else ['bird_auto', 'bird_confidence']

_, kps_gt, _, _ = pose_estimation.infer_single_image(
    model_pose, f'test_images/{img_name}.png', input_img_size=pose_estimation.IMG_SIZE, return_kps=True)
img_orig = cv2.imread(f'test_images/{img_name}.png')
kps_norm, _, _, _ = pose.normalize_keypoints_to_spin(kps_gt, img_orig.shape[:2])

for name in result_names:
    try:
        with open(f'results/{name}/{img_name}/dc.pkl', 'rb') as f:
            data = pickle.load(f)
    except:
        print(f'{name}: NOT FOUND')
        continue

    go = torch.tensor(data['global_orient']).float().unsqueeze(0)
    bp = torch.tensor(data['body_pose']).float().unsqueeze(0)
    bt = torch.tensor(data['betas']).float().unsqueeze(0)

    with torch.no_grad():
        out = smpl(global_orient=go.cuda(), body_pose=bp.cuda(), betas=bt.cuda(), pose2rot=True)

    joints = out.joints.squeeze(0).cpu().numpy()
    joints_sel = joints[selector]

    cam = data['camera_s_t'].flatten()
    j2d = joints_sel + np.array([0, 0, 0])
    j2d[:, :2] += cam[1:]
    j2d = cam[0] * j2d + 1
    j2d = spin.constants.IMG_RES / 2 * j2d
    j2d = j2d[:, :2]

    err = np.linalg.norm(j2d - kps_norm, axis=1)
    print(f'{name}: {err.mean():.2f}px')
