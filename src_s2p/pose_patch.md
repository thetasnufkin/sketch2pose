# pose.py への修正パッチ
# 適用方法：手動で該当箇所を修正してください

## 修正1: 1876-1886行目（信頼度を受け取る）

### 変更前:
```python
        # use 2d keypoints detection
        (
            img_original,
            predicted_keypoints_2d,
            _,
            _,
        ) = pose_estimation.infer_single_image(
            model_pose,
            img_path,
            input_img_size=pose_estimation.IMG_SIZE,
            return_kps=True,
        )
```

### 変更後:
```python
        # use 2d keypoints detection
        (
            img_original,
            predicted_keypoints_2d,
            confidence,
            _,
        ) = pose_estimation.infer_single_image(
            model_pose,
            img_path,
            input_img_size=pose_estimation.IMG_SIZE,
            return_kps=True,
        )
```

## 修正2: 1886行目の直後に追加

以下のコードを1886行目（infer_single_imageの閉じ括弧）の直後に追加：

```python
        # 信頼度スコアをloss_parallelに設定
        loss_parallel.confidence = torch.from_numpy(confidence.squeeze()).float().to(device)
```

これにより、HRNetが出力した各関節の信頼度スコアが
losses.Parallelクラスに渡され、loss計算時に重み付けされます。

信頼度が低い関節（隠れている・曖昧な検出）のloss寄与が下がり、
SMPL-Xの骨格制約に任せる形になります。
