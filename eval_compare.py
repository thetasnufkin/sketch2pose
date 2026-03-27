import sys, pickle, numpy as np, torch, cv2
sys.path.insert(0, 'src_s2p')
import smplx, pose_estimation, pose, spin

model_pose = cv2.dnn.readNetFromONNX('models/hrn_w48_384x288.onnx')
smpl = spin.SMPLX('models/smplx', batch_size=1, create_transl=False, use_pca=False, flat_hand_mean=False, gender='neutral')
smpl.to('cuda')
selector = pose.get_selector()

_, kps_gt, _, _ = pose_estimation.infer_single_image(
    model_pose, 'test_images/bird.png', input_img_size=pose_estimation.IMG_SIZE, return_kps=True)
img_orig = cv2.imread('test_images/bird.png')
kps_norm, _, _, _ = pose.normalize_keypoints_to_spin(kps_gt, img_orig.shape[:2])

KPS = pose_estimation.KPS

for name in ['bird_auto', 'bird_confidence']:
    with open(f'results/{name}/bird/dc.pkl', 'rb') as f:
        data = pickle.load(f)

    go = torch.tensor(data['global_orient']).float()
    if go.dim() == 1: go = go.unsqueeze(0)
    bp = torch.tensor(data['body_pose']).float()
    if bp.dim() == 1: bp = bp.unsqueeze(0)
    bt = torch.tensor(data['betas']).float()
    if bt.dim() == 1: bt = bt.unsqueeze(0)

    with torch.no_grad():
        out = smpl(global_orient=go.cuda(), body_pose=bp.cuda(), betas=bt.cuda(), pose2rot=True)

    joints = out.joints.squeeze(0).cpu().numpy()
    joints_sel = joints[selector]

    cam = data['camera_s_t'].flatten()
    scale = cam[0]
    trans = np.zeros(3)
    trans[:2] = cam[1:]
    j2d = joints_sel + trans
    j2d = scale * j2d + 1
    j2d = spin.constants.IMG_RES / 2 * j2d
    j2d = j2d[:, :2]

    err = np.linalg.norm(j2d - kps_norm, axis=1)
    print(f'\n=== {name} === (Mean: {err.mean():.2f}px)')
    for i in range(len(KPS)):
        print(f'  {i:2d} {KPS[i]:20s}: err={err[i]:6.2f}px')
