import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import math
import traceback

# ✅ Matplotlib 백엔드 설정 (최우선)
import matplotlib
matplotlib.use('Agg')  # GUI 없는 백엔드 강제 설정
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
plt.ioff()  # 인터랙티브 모드 비활성화
import seaborn as sns
from PIL import Image
import cv2

# SpikingJelly functional 추가
try:
    from spikingjelly.activation_based import functional
    SPIKINGJELLY_FUNCTIONAL_AVAILABLE = True
except ImportError:
    try:
        from spikingjelly.clock_driven import functional
        SPIKINGJELLY_FUNCTIONAL_AVAILABLE = True
    except ImportError:
        SPIKINGJELLY_FUNCTIONAL_AVAILABLE = False

# ================== 핵심 수정: 실제 패치 위치 계산 함수들 ==================
def _safe_epoch_format(epoch) -> str:
    """✅ epoch를 안전하게 포맷팅"""
    if isinstance(epoch, (int, float)):
        return f"{int(epoch):03d}"
    else:
        return str(epoch)

def _calculate_patch_positions(input_size, patch_size):
    """
    ✅ 입력 이미지에서 각 패치의 실제 2D 위치 계산
    Args:
        input_size: (H, W) 입력 이미지 크기
        patch_size: 패치 크기
    Returns:
        patch_positions: [(y, x), ...] 각 패치의 실제 (row, col) 위치
        grid_shape: (patch_h, patch_w) 패치 그리드 형태
    """
    H, W = input_size
    patch_h, patch_w = H // patch_size, W // patch_size
    positions = []
    for i in range(patch_h):
        for j in range(patch_w):
            positions.append((i, j))  # 실제 2D 위치 (row, col)
    return positions, (patch_h, patch_w)

def _map_patches_to_image_positions(patch_scores, input_size, patch_size):
    """
    ✅ 패치별 스코어를 실제 이미지 위치에 정확히 매핑
    Args:
        patch_scores: [N] 패치별 어텐션 스코어
        input_size: (H, W) 원본 입력 이미지 크기
        patch_size: 패치 크기
    Returns:
        spatial_map: (H, W) 실제 이미지 위치에 매핑된 어텐션 맵
    """
    H, W = input_size
    # 실제 패치 위치 계산
    patch_positions, grid_shape = _calculate_patch_positions(input_size, patch_size)
    # 패치 스코어를 실제 위치에 매핑
    if len(patch_scores) == len(patch_positions):
        attention_grid = np.zeros(grid_shape)
        for idx, score in enumerate(patch_scores):
            if idx < len(patch_positions):
                y, x = patch_positions[idx]  # 실제 (row, col) 위치
                attention_grid[y, x] = score
    else:
        # Fallback: square grid 시도
        sqrt_patches = int(np.sqrt(len(patch_scores)))
        if sqrt_patches * sqrt_patches == len(patch_scores):
            attention_grid = np.zeros((sqrt_patches, sqrt_patches))
            for idx, score in enumerate(patch_scores):
                y, x = divmod(idx, sqrt_patches)
                attention_grid[y, x] = score
        else:
            return None
    # 입력 이미지 크기로 업샘플링
    try:
        from scipy.ndimage import zoom
        scale_h = H / attention_grid.shape[0]
        scale_w = W / attention_grid.shape[1]
        spatial_map = zoom(attention_grid, (scale_h, scale_w), order=1)
    except ImportError:
        # scipy 없을 경우 단순 반복
        repeat_h = H // attention_grid.shape[0]
        repeat_w = W // attention_grid.shape[1]
        spatial_map = np.repeat(np.repeat(attention_grid, repeat_h, axis=0), repeat_w, axis=1)
        spatial_map = spatial_map[:H, :W]
    return spatial_map

def _map_sparse_tokens_to_image(values, spatial_indices, grid_size, input_size):
    """
    ✅ sparse attention의 spatial_indices를 사용하여 실제 이미지 위치에 매핑
    Args:
        values: 토큰별 값 [N]
        spatial_indices: 토큰의 공간적 인덱스 [N]
        grid_size: 그리드 크기 (H, W)
        input_size: 원본 입력 이미지 크기 (H, W)
    Returns:
        spatial_map: (input_H, input_W) 형태의 공간적 맵
    """
    if spatial_indices is None or grid_size is None:
        return None
    H_grid, W_grid = grid_size
    H_input, W_input = input_size
    # 그리드 레벨에서 먼저 매핑
    grid = np.full((H_grid, W_grid), np.nan, dtype=values.dtype)
    for i, (val, idx) in enumerate(zip(values, spatial_indices)):
        if idx < 0 or i >= len(values):  # 패딩 토큰 skip
            continue
        y, x = divmod(int(idx), W_grid)
        if 0 <= y < H_grid and 0 <= x < W_grid:
            grid[y, x] = val
    # 입력 이미지 크기로 업샘플링
    if H_grid != H_input or W_grid != W_input:
        try:
            from scipy.ndimage import zoom
            scale_h = H_input / H_grid
            scale_w = W_input / W_grid
            spatial_map = zoom(grid, (scale_h, scale_w), order=1)
        except ImportError:
            repeat_h = H_input // H_grid
            repeat_w = W_input // W_grid
            spatial_map = np.repeat(np.repeat(grid, repeat_h, axis=0), repeat_w, axis=1)
            spatial_map = spatial_map[:H_input, :W_input]
    else:
        spatial_map = grid
    return spatial_map

def _extract_patch_attention_scores(attention_weights, method='mean'):
    """
    ✅ Multi-head attention에서 패치별 중요도 스코어 추출
    """
    if attention_weights.dim() != 4:
        return None
    B, H, L, L = attention_weights.shape
    if method == 'mean':
        patch_scores = attention_weights.mean(dim=1).mean(dim=1)  # [B, L]
    elif method == 'max':
        patch_scores = attention_weights.mean(dim=1).max(dim=1)[0]  # [B, L]
    elif method == 'sum':
        patch_scores = attention_weights.mean(dim=1).sum(dim=1)  # [B, L]
    elif method == 'cls':
        patch_scores = attention_weights.mean(dim=1)[:, 0, :]  # [B, L]
    else:
        patch_scores = attention_weights.mean(dim=1).mean(dim=1)
    return patch_scores

# ================== 새로 추가된 MSP 어텐션 시각화 함수들 ==================
def extract_msp_attention_info(model, spike_info_list):
    """✅ MSP 어텐션 정보 추출"""
    try:
        msp_module = None
        if hasattr(model, 'msp'):
            msp_module = model.msp
        elif hasattr(model, 'module') and hasattr(model.module, 'msp'):
            msp_module = model.module.msp
        if msp_module is None:
            print("[WARNING] No MSP module found in model")
            return None
        attention_info = []
        # MSP 모듈의 attentions 정보 추출
        if hasattr(msp_module, 'attentions'):
            for i, attn_layer in enumerate(msp_module.attentions):
                if hasattr(attn_layer, 'last_attention_weights'):
                    attn_weights = attn_layer.last_attention_weights
                    if attn_weights is not None:
                        attention_info.append({
                            'scale_idx': i,
                            'scale_size': msp_module.patch_scales[i] if i < len(msp_module.patch_scales) else None,
                            'attention_weights': attn_weights.detach().cpu(),
                            'spike_info': spike_info_list[i] if i < len(spike_info_list) else None
                        })
        # 대안: spike_info_list에서 직접 정보 추출
        if not attention_info and spike_info_list:
            for i, spike_info in enumerate(spike_info_list):
                if hasattr(spike_info, 'firing_rate') and spike_info.firing_rate is not None:
                    # firing_rate를 기반으로 pseudo attention 계산
                    fr = spike_info.firing_rate  # [B, N, C]
                    pseudo_attention = F.softmax(fr.mean(dim=-1), dim=-1)  # [B, N]
                    attention_info.append({
                        'scale_idx': i,
                        'scale_size': getattr(spike_info, 'resolution_level', None),
                        'attention_weights': pseudo_attention.unsqueeze(1),  # [B, 1, N]
                        'spike_info': spike_info
                    })
        return attention_info
    except Exception as e:
        print(f"[ERROR] MSP attention extraction failed: {e}")
        return None

def visualize_msp_attention_maps(model, input_data, epoch, save_dir: Path):
    """✅ MSP 어텐션 맵 전용 시각화 - 2D 히트맵으로 표현"""
    try:
        epoch_str = _safe_epoch_format(epoch)
        model.eval()
        with torch.no_grad():
            # Forward pass to get MSP outputs
            if hasattr(model, 'forward_with_msp_info'):
                logits, spike_info_list = model.forward_with_msp_info(input_data)
            else:
                # 대안: 단계별 forward
                if hasattr(model, 'senc'):
                    senc_out = model.senc(input_data)
                    if hasattr(model, 'msp'):
                        spike_info_list = model.msp(senc_out)
                    else:
                        spike_info_list = [senc_out]
                else:
                    print("[WARNING] Cannot extract MSP info")
                    return
        # MSP 어텐션 정보 추출
        attention_info = extract_msp_attention_info(model, spike_info_list)
        if not attention_info:
            print("[WARNING] No MSP attention information found")
            return
        # 입력 이미지 크기
        input_size = (input_data.shape[-2], input_data.shape[-1])
        # 시각화
        num_scales = len(attention_info)
        fig, axes = plt.subplots(2, num_scales, figsize=(num_scales * 5, 10))
        if num_scales == 1:
            axes = axes.reshape(-1, 1)
        for i, attn_info in enumerate(attention_info):
            scale_idx = attn_info['scale_idx']
            scale_size = attn_info['scale_size']
            attn_weights = attn_info['attention_weights']
            spike_info = attn_info['spike_info']
            # 첫 번째 샘플의 어텐션 가중치
            if attn_weights.dim() == 3:
                attn_sample = attn_weights[0, 0].numpy()  # [N]
            else:
                attn_sample = attn_weights[0].numpy()  # [N]
            # 상단: 2D 히트맵
            ax_top = axes[0, i]
            # Grid 정보 추출
            if spike_info and hasattr(spike_info, 'grid_size') and spike_info.grid_size:
                grid_h, grid_w = spike_info.grid_size
                # 어텐션 가중치를 2D 그리드로 변환
                if len(attn_sample) == grid_h * grid_w:
                    attn_2d = attn_sample.reshape(grid_h, grid_w)
                else:
                    # 패딩 또는 자르기
                    target_size = grid_h * grid_w
                    if len(attn_sample) < target_size:
                        padded = np.pad(attn_sample, (0, target_size - len(attn_sample)), 'constant')
                        attn_2d = padded.reshape(grid_h, grid_w)
                    else:
                        attn_2d = attn_sample[:target_size].reshape(grid_h, grid_w)
                # 입력 이미지 크기로 업샘플링
                try:
                    from scipy.ndimage import zoom
                    scale_h = input_size[0] / grid_h
                    scale_w = input_size[1] / grid_w
                    attn_upsampled = zoom(attn_2d, (scale_h, scale_w), order=1)
                except ImportError:
                    repeat_h = input_size[0] // grid_h
                    repeat_w = input_size[1] // grid_w
                    attn_upsampled = np.repeat(np.repeat(attn_2d, repeat_h, axis=0), repeat_w, axis=1)
                    attn_upsampled = attn_upsampled[:input_size[0], :input_size[1]]
                im = ax_top.imshow(attn_upsampled, cmap='hot', interpolation='bilinear')
                ax_top.set_title(f'MSP Scale {scale_idx} (Size: {scale_size})\n2D Attention Heatmap')
                ax_top.set_xlabel('Width (pixels)')
                ax_top.set_ylabel('Height (pixels)')
                plt.colorbar(im, ax=ax_top, fraction=0.046, pad=0.04)
            else:
                # Fallback: square grid 시도
                sqrt_n = int(np.sqrt(len(attn_sample)))
                if sqrt_n * sqrt_n == len(attn_sample):
                    attn_2d = attn_sample.reshape(sqrt_n, sqrt_n)
                    im = ax_top.imshow(attn_2d, cmap='hot', interpolation='bilinear')
                    ax_top.set_title(f'MSP Scale {scale_idx}\n2D Attention Heatmap')
                    plt.colorbar(im, ax=ax_top, fraction=0.046, pad=0.04)
                else:
                    ax_top.text(0.5, 0.5, f'Cannot reshape\n{len(attn_sample)} tokens\nto 2D grid',
                                ha='center', va='center', transform=ax_top.transAxes)
                    ax_top.set_title(f'MSP Scale {scale_idx}')
                    ax_top.axis('off')
            # 하단: 분포 히스토그램
            ax_bottom = axes[1, i]
            ax_bottom.hist(attn_sample, bins=20, alpha=0.7, color='orange', edgecolor='black')
            ax_bottom.axvline(attn_sample.mean(), color='red', linestyle='--', linewidth=2,
                              label=f'Mean: {attn_sample.mean():.4f}')
            ax_bottom.set_xlabel('Attention Weight')
            ax_bottom.set_ylabel('Frequency')
            ax_bottom.set_title(f'Scale {scale_idx} Distribution')
            ax_bottom.legend()
            ax_bottom.grid(True, alpha=0.3)
        plt.suptitle(f'MSP Multi-Scale Attention Maps (2D Heatmaps) - Epoch {epoch}', fontsize=16)
        plt.tight_layout()
        save_path = save_dir / f"msp_attention_maps_epoch_{epoch_str}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"[INFO] ✅ MSP attention maps saved: {save_path}")
    except Exception as e:
        print(f"[ERROR] ❌ MSP attention visualization failed: {e}")
        import traceback
        traceback.print_exc()
        plt.close('all')

def visualize_sc_topk_masks(model, input_data, epoch, save_dir: Path):
    """✅ SC top-k 마스크 시각화"""
    try:
        epoch_str = _safe_epoch_format(epoch)
        model.eval()
        with torch.no_grad():
            # Forward pass
            if hasattr(model, 'forward_with_info'):
                logits, spike_info = model.forward_with_info(input_data)
            else:
                logits = model(input_data)
                spike_info = None
        # SC 모듈에서 top-k 마스크 정보 추출
        sc_module = None
        if hasattr(model, 'sc'):
            sc_module = model.sc
        elif hasattr(model, 'module') and hasattr(model.module, 'sc'):
            sc_module = model.module.sc
        if sc_module is None:
            print("[WARNING] No SC module found")
            return
        # Top-k 마스크 정보 추출
        top_k_info = None
        if hasattr(sc_module, 'attention_map') and sc_module.attention_map is not None:
            attention_map = sc_module.attention_map.detach().cpu()
            # Top-k 마스크 계산
            B, N = attention_map.shape
            top_k_masks = []
            selected_indices = []
            for b in range(B):
                attn_b = attention_map[b]
                mask = attn_b > 0  # 선택된 토큰들
                indices = torch.where(mask)[0]
                top_k_masks.append(mask)
                selected_indices.append(indices)
            top_k_info = {
                'masks': top_k_masks,
                'selected_indices': selected_indices,
                'attention_weights': attention_map,
                'grid_size': getattr(spike_info, 'grid_size', None) if spike_info else None
            }
        if top_k_info is None:
            print("[WARNING] No top-k mask information found")
            return
        # 입력 이미지 크기
        input_size = (input_data.shape[-2], input_data.shape[-1])
        # 시각화
        B = len(top_k_info['masks'])
        sample_idx = 0  # 첫 번째 샘플만 시각화
        if sample_idx >= B:
            print(f"[WARNING] Sample index {sample_idx} >= batch size {B}")
            return
        mask = top_k_info['masks'][sample_idx]
        selected_idx = top_k_info['selected_indices'][sample_idx]
        attn_weights = top_k_info['attention_weights'][sample_idx]
        grid_size = top_k_info['grid_size']
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        # 1. Top-k 마스크 시각화
        ax1 = axes[0]
        mask_np = mask.numpy()
        if grid_size:
            H, W = grid_size
            if len(mask_np) == H * W:
                mask_2d = mask_np.reshape(H, W)
            else:
                sqrt_n = int(np.sqrt(len(mask_np)))
                if sqrt_n * sqrt_n == len(mask_np):
                    mask_2d = mask_np.reshape(sqrt_n, sqrt_n)
                else:
                    mask_2d = None
        else:
            sqrt_n = int(np.sqrt(len(mask_np)))
            if sqrt_n * sqrt_n == len(mask_np):
                mask_2d = mask_np.reshape(sqrt_n, sqrt_n)
            else:
                mask_2d = None
        if mask_2d is not None:
            im1 = ax1.imshow(mask_2d, cmap='RdYlBu', interpolation='nearest')
            ax1.set_title('Top-K Selection Mask')
            ax1.set_xlabel('Token X Position')
            ax1.set_ylabel('Token Y Position')
            plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        else:
            ax1.bar(range(len(mask_np)), mask_np.astype(int), alpha=0.7, color='blue')
            ax1.set_title('Top-K Selection Mask (1D)')
            ax1.set_xlabel('Token Index')
            ax1.set_ylabel('Selected (1) / Not Selected (0)')
            ax1.grid(True, alpha=0.3)
        # 2. 선택된 토큰들의 어텐션 가중치
        ax2 = axes[1]
        attn_np = attn_weights.numpy()
        if mask_2d is not None:
            attn_2d = np.zeros_like(mask_2d)
            attn_flat = attn_np.flatten() if attn_np.ndim > 1 else attn_np
            for i, is_selected in enumerate(mask_np):
                if is_selected and i < len(attn_flat):
                    y, x = divmod(i, mask_2d.shape[1])
                    attn_2d[y, x] = attn_flat[i]
            im2 = ax2.imshow(attn_2d, cmap='hot', interpolation='bilinear')
            ax2.set_title('Selected Tokens Attention Weights')
            ax2.set_xlabel('Token X Position')
            ax2.set_ylabel('Token Y Position')
            plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        else:
            selected_weights = attn_np[mask_np]
            ax2.scatter(selected_idx.numpy(), selected_weights, color='red', s=40, alpha=0.7)
            ax2.set_title('Selected Tokens Attention Weights')
            ax2.set_xlabel('Token Index')
            ax2.set_ylabel('Attention Weight')
            ax2.grid(True, alpha=0.3)
        # 3. 선택 비율 통계
        ax3 = axes[2]
        selection_ratio = mask_np.mean()
        total_tokens = len(mask_np)
        selected_tokens = mask_np.sum()
        categories = ['Selected', 'Not Selected']
        values = [selected_tokens, total_tokens - selected_tokens]
        colors = ['red', 'lightgray']
        ax3.pie(values, labels=categories, colors=colors, autopct='%1.1f%%', startangle=90)
        ax3.set_title(f'Token Selection Ratio\n({selected_tokens}/{total_tokens} = {selection_ratio:.1%})')
        # 4. 어텐션 가중치 분포
        ax4 = axes[3]
        ax4.hist(attn_np, bins=20, alpha=0.7, color='blue', edgecolor='black', label='All tokens')
        if len(selected_idx) > 0:
            selected_weights = attn_np[selected_idx.numpy()]
            ax4.hist(selected_weights, bins=10, alpha=0.7, color='red', edgecolor='black', label='Selected tokens')
        ax4.axvline(attn_np.mean(), color='blue', linestyle='--', alpha=0.7, label=f'Mean: {attn_np.mean():.4f}')
        ax4.set_xlabel('Attention Weight')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Attention Weight Distribution')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        plt.suptitle(f'SC Top-K Mask Analysis - Epoch {epoch}', fontsize=16)
        plt.tight_layout()
        save_path = save_dir / f"sc_topk_masks_epoch_{epoch_str}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"[INFO] ✅ SC top-k masks saved: {save_path}")
    except Exception as e:
        print(f"[ERROR] ❌ SC top-k mask visualization failed: {e}")
        import traceback
        traceback.print_exc()
        plt.close('all')

def create_enhanced_firing_heatmaps(firing_data, save_path=None):
    """✅ 향상된 firing rate 히트맵 생성"""
    try:
        if isinstance(firing_data, torch.Tensor):
            firing_np = firing_data.detach().cpu().numpy()
        else:
            firing_np = np.array(firing_data)
        # 차원 처리
        if firing_np.ndim == 3:
            firing_np = firing_np[0]  # 첫 번째 샘플
        if firing_np.ndim > 2:
            firing_np = firing_np.mean(axis=tuple(range(firing_np.ndim-2)))
        # 정규화
        if firing_np.max() > firing_np.min():
            firing_norm = (firing_np - firing_np.min()) / (firing_np.max() - firing_np.min())
        else:
            firing_norm = firing_np
        # 다중 시각화
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        # 1. Viridis 컬러맵
        im1 = axes[0, 0].imshow(firing_norm, cmap='viridis', interpolation='bilinear')
        axes[0, 0].set_title('Firing Rate (Viridis)')
        axes[0, 0].axis('off')
        plt.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04)
        # 2. Plasma 컬러맵
        im2 = axes[0, 1].imshow(firing_norm, cmap='plasma', interpolation='bilinear')
        axes[0, 1].set_title('Firing Rate (Plasma)')
        axes[0, 1].axis('off')
        plt.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)
        # 3. Inferno 컬러맵
        im3 = axes[0, 2].imshow(firing_norm, cmap='inferno', interpolation='bilinear')
        axes[0, 2].set_title('Firing Rate (Inferno)')
        axes[0, 2].axis('off')
        plt.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.04)
        # 4. 컨투어 라인 추가
        ax4 = axes[1, 0]
        im4 = ax4.imshow(firing_norm, cmap='hot', interpolation='bilinear')
        contours = ax4.contour(firing_norm, levels=10, colors='white', alpha=0.6, linewidths=1)
        ax4.clabel(contours, inline=True, fontsize=8, fmt='%.2f')
        ax4.set_title('Firing Rate with Contours')
        ax4.axis('off')
        plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)
        # 5. 3D 표면 플롯
        ax5 = axes[1, 1]
        if firing_norm.size > 4:
            try:
                ax5.remove()
                ax5 = fig.add_subplot(2, 3, 5, projection='3d')
                H, W = firing_norm.shape
                X = np.arange(W)
                Y = np.arange(H)
                X, Y = np.meshgrid(X, Y)
                surf = ax5.plot_surface(X, Y, firing_norm, cmap='coolwarm',
                                        rstride=max(1, H//20), cstride=max(1, W//20),
                                        antialiased=True, alpha=0.8)
                ax5.set_title('3D Firing Rate Surface')
                ax5.set_xlabel('Width')
                ax5.set_ylabel('Height')
                ax5.set_zlabel('Firing Rate')
                ax5.view_init(elev=45, azim=-60)
            except Exception as e3d:
                ax5.text(0.5, 0.5, f'3D plot failed:\n{str(e3d)}',
                         ha='center', va='center', transform=ax5.transAxes)
                ax5.set_title('3D Plot Error')
                ax5.axis('off')
        else:
            ax5.text(0.5, 0.5, 'Data too small\nfor 3D plot',
                     ha='center', va='center', transform=ax5.transAxes)
            ax5.set_title('3D Plot N/A')
            ax5.axis('off')
        # 6. 통계 정보 오버레이
        ax6 = axes[1, 2]
        im6 = ax6.imshow(firing_norm, cmap='RdYlBu', interpolation='bilinear')
        # 통계 정보 텍스트
        stats_text = f"""
Shape: {firing_norm.shape}
Mean: {firing_norm.mean():.4f}
Std: {firing_norm.std():.4f}
Min: {firing_norm.min():.4f}
Max: {firing_norm.max():.4f}
Sparsity: {(firing_norm == 0).mean():.2%}
"""
        ax6.text(0.02, 0.98, stats_text, transform=ax6.transAxes,
                 fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        ax6.set_title('Enhanced Firing Rate with Stats')
        ax6.axis('off')
        plt.colorbar(im6, ax=ax6, fraction=0.046, pad=0.04)
        plt.suptitle('Enhanced Firing Rate Heatmaps', fontsize=16)
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"[INFO] ✅ Enhanced firing heatmaps saved: {save_path}")
        plt.close()
    except Exception as e:
        print(f"[ERROR] ❌ Enhanced firing heatmap creation failed: {e}")
        plt.close('all')

def visualize_3d_spike_events(spike_data, save_path=None, sample_idx=0):
    """✅ 3D 스파이크 이벤트 시각화"""
    try:
        if isinstance(spike_data, torch.Tensor):
            spike_np = spike_data.detach().cpu().numpy()
        else:
            spike_np = np.array(spike_data)
        # 차원 확인 및 처리
        if spike_np.ndim == 5:  # [B, T, C, H, W]
            B, T, C, H, W = spike_np.shape
            data = spike_np[sample_idx]  # [T, C, H, W]
        elif spike_np.ndim == 4:  # [T, C, H, W]
            data = spike_np
            T, C, H, W = data.shape
        else:
            print(f"[ERROR] Unexpected spike data shape: {spike_np.shape}")
            return
        # 채널 통합 (이벤트 데이터의 경우 양/음 극성 합성)
        if C == 2:  # DVS 이벤트 데이터
            spike_events = data[:, 0] + data[:, 1]  # [T, H, W]
        else:
            spike_events = data.mean(axis=1)  # [T, H, W]
        # 시각화
        fig = plt.figure(figsize=(20, 15))
        # 1. 시간별 스파이크 밀도 (2D 히트맵)
        ax1 = fig.add_subplot(2, 3, 1)
        spike_density = spike_events.sum(axis=(1, 2))  # [T]
        ax1.plot(spike_density, 'b-', linewidth=2)
        ax1.set_title('Spike Density Over Time')
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Total Spikes')
        ax1.grid(True, alpha=0.3)
        # 2. 공간별 스파이크 밀도 (전체 시간 합산)
        ax2 = fig.add_subplot(2, 3, 2)
        spatial_density = spike_events.sum(axis=0)  # [H, W]
        im2 = ax2.imshow(spatial_density, cmap='hot', interpolation='bilinear')
        ax2.set_title('Spatial Spike Density (All Time)')
        ax2.set_xlabel('Width')
        ax2.set_ylabel('Height')
        ax2.axis('off')
        plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        # 3. 3D 스캐터 플롯 (서브샘플링)
        ax3 = fig.add_subplot(2, 3, 3, projection='3d')
        # 스파이크 위치 추출 (서브샘플링으로 성능 개선)
        spike_positions = np.where(spike_events > 0.1)  # threshold 적용
        if len(spike_positions[0]) > 1000:  # 너무 많으면 서브샘플링
            indices = np.random.choice(len(spike_positions[0]), 1000, replace=False)
            t_coords = spike_positions[0][indices]
            h_coords = spike_positions[1][indices]
            w_coords = spike_positions[2][indices]
            spike_vals = spike_events[spike_positions][indices]
        else:
            t_coords = spike_positions[0]
            h_coords = spike_positions[1]
            w_coords = spike_positions[2]
            spike_vals = spike_events[spike_positions]
        if len(t_coords) > 0:
            scatter = ax3.scatter(w_coords, h_coords, t_coords,
                                  c=spike_vals, cmap='hot', s=20, alpha=0.6)
            ax3.set_title('3D Spike Events')
            ax3.set_xlabel('Width')
            ax3.set_ylabel('Height')
            ax3.set_zlabel('Time')
            ax3.view_init(elev=20, azim=45)
            plt.colorbar(scatter, ax=ax3, shrink=0.6, aspect=10)
        else:
            ax3.text(0.5, 0.5, 0.5, 'No significant\nspikes found',
                     ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('3D Spike Events (No Data)')
        # 4. 시간별 프레임 몽타주
        ax4 = fig.add_subplot(2, 3, 4)
        # 시간 스텝 선택 (최대 8개)
        time_steps = np.linspace(0, T-1, min(8, T), dtype=int)
        montage_rows = 2
        montage_cols = 4
        montage = np.zeros((H * montage_rows, W * montage_cols))
        for i, t in enumerate(time_steps):
            if i >= montage_rows * montage_cols:
                break
            row = i // montage_cols
            col = i % montage_cols
            frame = spike_events[t]
            montage[row*H:(row+1)*H, col*W:(col+1)*W] = frame
        im4 = ax4.imshow(montage, cmap='viridis', interpolation='nearest')
        ax4.set_title('Time Frame Montage')
        ax4.axis('off')
        plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)
        # 5. 시공간 슬라이스 (중심 라인)
        ax5 = fig.add_subplot(2, 3, 5)
        # 수직 중심 라인의 시공간 변화
        center_w = W // 2
        spatiotemporal_slice = spike_events[:, :, center_w]  # [T, H]
        im5 = ax5.imshow(spatiotemporal_slice.T, cmap='plasma', aspect='auto', interpolation='bilinear')
        ax5.set_title(f'Spatiotemporal Slice (W={center_w})')
        ax5.set_xlabel('Time Step')
        ax5.set_ylabel('Height')
        plt.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)
        # 6. 통계 정보
        ax6 = fig.add_subplot(2, 3, 6)
        total_spikes = spike_events.sum()
        mean_firing = spike_events.mean()
        max_firing = spike_events.max()
        sparsity = (spike_events == 0).mean()
        # 시간별 활성도 변화
        temporal_activity = spike_events.sum(axis=(1, 2))
        peak_time = np.argmax(temporal_activity)
        stats_text = f"""
3D Spike Event Statistics:
Shape: {spike_events.shape} (T×H×W)
Total Spikes: {total_spikes:.0f}
Mean Firing Rate: {mean_firing:.4f}
Max Firing Rate: {max_firing:.4f}
Sparsity: {sparsity:.2%}
Temporal Analysis:
Peak Activity Time: {peak_time}/{T-1}
Peak Activity Value: {temporal_activity[peak_time]:.0f}
Spatial Analysis:
Active Pixels: {(spike_events > 0).any(axis=0).sum()}/{H*W}
"""
        ax6.text(0.05, 0.95, stats_text, transform=ax6.transAxes,
                 fontsize=11, verticalalignment='top',
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
        ax6.set_title('3D Spike Statistics')
        ax6.axis('off')
        plt.suptitle(f'3D Spike Event Visualization (Sample {sample_idx})', fontsize=16)
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"[INFO] ✅ 3D spike events saved: {save_path}")
        plt.close()
    except Exception as e:
        print(f"[ERROR] ❌ 3D spike event visualization failed: {e}")
        import traceback
        traceback.print_exc()
        plt.close('all')

# ================== 기존 호환성 함수들 ==================
def _tokens_to_grid(values, spatial_indices, grid_size):
    """✅ 기존 호환성을 위한 토큰-그리드 변환"""
    if spatial_indices is None or grid_size is None:
        return None
    H, W = grid_size
    grid = np.full((H, W), np.nan, dtype=values.dtype)
    for i, (val, idx) in enumerate(zip(values, spatial_indices)):
        if idx < 0 or i >= len(values):
            continue
        y, x = divmod(int(idx), W)
        if 0 <= y < H and 0 <= x < W:
            grid[y, x] = val
    return grid

def visualize_event_data_as_image(event_data: torch.Tensor, save_path: str = None,
                                  sample_idx: int = 0, title: str = "DVS Event Data"):
    """✅ DVS 이벤트 데이터 시각화"""
    try:
        if event_data.dim() == 5:  # [B, T, C, H, W]
            data = event_data[sample_idx].sum(dim=0)  # [C, H, W]
        elif event_data.dim() == 4:  # [B, C, H, W]
            data = event_data[sample_idx]  # [C, H, W]
        else:
            print(f"[ERROR] Unexpected data shape: {event_data.shape}")
            return None
        data_np = data.detach().cpu().numpy()
        fig, ax = plt.subplots(figsize=(8, 8))
        if data_np.shape[0] == 2:  # DVS 데이터
            H, W = data_np.shape[1], data_np.shape[2]
            rgb_image = np.zeros((H, W, 3))
            rgb_image[:, :, 0] = np.clip(data_np[0], 0, 1)  # Red for positive
            rgb_image[:, :, 2] = np.clip(data_np[1], 0, 1)  # Blue for negative
            ax.imshow(rgb_image)
        else:
            grayscale = data_np[0] if data_np.shape[0] > 0 else data_np.mean(axis=0)
            ax.imshow(grayscale, cmap='gray')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.axis('off')
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
            print(f"[SAVE] {save_path}")
        plt.close()
        return rgb_image if data_np.shape[0] == 2 else grayscale
    except Exception as e:
        print(f"[ERROR] Event data visualization failed: {e}")
        plt.close('all')
        return None

def visualize_firing_map(firing_map, save_path=None, title="Firing Rate Map", force_2d=False):
    """✅ Seaborn 히트맵으로 변경: 발화율 소수점 표시"""
    try:
        if isinstance(firing_map, torch.Tensor):
            fm_np = firing_map.detach().cpu().numpy()
        else:
            fm_np = np.array(firing_map)
        if fm_np.ndim == 3:
            fm_np = fm_np[0]
        if fm_np.ndim > 2:
            fm_np = fm_np.mean(axis=tuple(range(fm_np.ndim-2)))
        # Patch별 발화율 계산 (소수점 2자리)
        if fm_np.max() > fm_np.min():
            fm_norm = (fm_np - fm_np.min()) / (fm_np.max() - fm_np.min())
        else:
            fm_norm = fm_np
        # Seaborn 히트맵
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(fm_norm, annot=True, fmt=".2f", cmap='viridis', cbar=True,
                    annot_kws={"size": 8}, ax=ax)
        ax.set_title(f'{title} (Patch Firing Rates)')
        ax.set_xlabel('Width')
        ax.set_ylabel('Height')
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"[SAVE] Enhanced firing map saved: {save_path}")
        plt.close()
    except Exception as e:
        print(f"[ERROR] Enhanced firing map visualization failed: {e}")
        plt.close('all')

def extract_sc_attention_weights(model, spike_info):
    """✅ SC attention weights 추출"""
    try:
        sc_module = None
        if hasattr(model, 'sc'):
            sc_module = model.sc
        elif hasattr(model, 'module') and hasattr(model.module, 'sc'):
            sc_module = model.module.sc
        if sc_module is None:
            print("[WARNING] No SC module found in model")
            return None
        with torch.no_grad():
            if hasattr(sc_module, 'attention_weights'):
                return sc_module.attention_weights.detach()
            elif hasattr(sc_module, 'attention_map'):
                return sc_module.attention_map.detach()
            else:
                if spike_info.firing_rate is not None:
                    B, N, C = spike_info.firing_rate.shape
                    attention_weights = torch.softmax(spike_info.firing_rate.mean(dim=-1), dim=-1)
                    return attention_weights.unsqueeze(1)
                else:
                    return None
    except Exception as e:
        print(f"[WARNING] SC attention extraction failed: {e}")
        return None

def visualize_sc_attention_map(attention_weights: torch.Tensor, spike_info,
                               save_path: str = None, sample_idx: int = 0):
    """✅ SC 어텐션 맵 시각화"""
    try:
        if attention_weights is None:
            print("[WARNING] Attention weights is None")
            return
        attn_weights = attention_weights.detach().cpu().numpy()
        if attn_weights.ndim == 3:
            attn_weights = attn_weights[sample_idx, 0]
        elif attn_weights.ndim == 2:
            attn_weights = attn_weights[sample_idx]
        if attn_weights.sum() > 0:
            attn_weights = attn_weights / (attn_weights.sum() + 1e-8)
        else:
            attn_weights = np.ones_like(attn_weights) / len(attn_weights)
        N = len(attn_weights)
        sqrt_n = int(N ** 0.5)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        if sqrt_n * sqrt_n == N:
            timing_map = attn_weights.reshape(sqrt_n, sqrt_n)
            im1 = axes[0].imshow(timing_map, cmap='plasma', interpolation='bilinear')
            axes[0].set_title('Spike Timing Map')
            axes[0].axis('off')
            plt.colorbar(im1, ax=axes[0], label='Time Step')
            timing_priority = np.exp(-attn_weights / 3.0)
            priority_map = timing_priority.reshape(sqrt_n, sqrt_n)
            im2 = axes[1].imshow(priority_map, cmap='viridis', interpolation='bilinear')
            axes[1].set_title('Timing Priority')
            axes[1].axis('off')
            plt.colorbar(im2, ax=axes[1], label='Priority')
        else:
            axes[0].hist(attn_weights, bins=20, alpha=0.7, color='orange', edgecolor='black')
            axes[0].set_xlabel('Spike Time')
            axes[0].set_ylabel('Count')
            axes[0].set_title('Timing Distribution')
            axes[0].grid(True, alpha=0.3)
            timing_priority = np.exp(-attn_weights / 3.0)
            axes[1].hist(timing_priority, bins=20, alpha=0.7, color='green', edgecolor='black')
            axes[1].set_xlabel('Priority')
            axes[1].set_ylabel('Count')
            axes[1].set_title('Priority Distribution')
            axes[1].grid(True, alpha=0.3)
        plt.suptitle('SC Attention Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
            print(f"[SAVE] {save_path}")
        plt.close()
    except Exception as e:
        print(f"[ERROR] SC attention visualization failed: {e}")
        plt.close('all')

def visualize_timing_map(spike_info, save_path=None, sample_idx=0, title="Spike Timing Map"):
    """✅ 타이밍 맵 시각화 (variance 통계 및 히스토그램 추가)"""
    try:
        if spike_info.timing_map is None:
            print("[WARNING] No timing map available")
            return
        timing = spike_info.timing_map[sample_idx].detach().cpu().numpy()
        interval = spike_info.interval_map[sample_idx].detach().cpu().numpy() if spike_info.interval_map is not None else None
        N = len(timing)
        sqrt_n = int(N ** 0.5)
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        # 1. Timing Map 히트맵
        if sqrt_n * sqrt_n == N:
            timing_map = timing.reshape(sqrt_n, sqrt_n)
            im1 = axes[0].imshow(timing_map, cmap='plasma', interpolation='bilinear')
            axes[0].set_title('Spike Timing Map')
            axes[0].axis('off')
            plt.colorbar(im1, ax=axes[0], label='Time Step')
        else:
            axes[0].hist(timing, bins=20, alpha=0.7, color='orange', edgecolor='black')
            axes[0].set_xlabel('Spike Time')
            axes[0].set_ylabel('Count')
            axes[0].set_title('Timing Distribution')
            axes[0].grid(True, alpha=0.3)
        # 2. Timing Variance 통계 및 히스토그램
        timing_var = np.var(timing)
        timing_stats = f"Timing Variance: {timing_var:.4f}\nMean: {np.mean(timing):.4f}\nStd: {np.std(timing):.4f}\nMin: {np.min(timing):.4f}\nMax: {np.max(timing):.4f}"
        sns.histplot(timing, bins=20, kde=True, ax=axes[1], color='blue')
        axes[1].set_title('Timing Variance Histogram')
        axes[1].text(0.05, 0.95, timing_stats, transform=axes[1].transAxes, fontsize=10, verticalalignment='top',
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        # 3. Interval Map 히트맵 (있을 경우)
        if interval is not None:
            if sqrt_n * sqrt_n == len(interval):
                interval_map = interval.reshape(sqrt_n, sqrt_n)
                im3 = axes[2].imshow(interval_map, cmap='viridis', interpolation='bilinear')
                axes[2].set_title('Interval Map')
                axes[2].axis('off')
                plt.colorbar(im3, ax=axes[2], label='Interval')
            else:
                axes[2].hist(interval, bins=20, alpha=0.7, color='green', edgecolor='black')
                axes[2].set_xlabel('Interval')
                axes[2].set_ylabel('Count')
                axes[2].set_title('Interval Distribution')
                axes[2].grid(True, alpha=0.3)
            # 4. Interval Variance 통계 및 히스토그램
            interval_var = np.var(interval)
            interval_stats = f"Interval Variance: {interval_var:.4f}\nMean: {np.mean(interval):.4f}\nStd: {np.std(interval):.4f}\nMin: {np.min(interval):.4f}\nMax: {np.max(interval):.4f}"
            sns.histplot(interval, bins=20, kde=True, ax=axes[3], color='purple')
            axes[3].set_title('Interval Variance Histogram')
            axes[3].text(0.05, 0.95, interval_stats, transform=axes[3].transAxes, fontsize=10, verticalalignment='top',
                         bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        else:
            axes[2].axis('off')
            axes[3].axis('off')
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"[SAVE] {save_path}")
            # 텍스트 파일로 통계 기록 (experiments 섹션용)
            stats_path = save_path.with_suffix('.txt')
            with open(stats_path, 'w') as f:
                f.write(f"Epoch: {epoch}\n\nTiming Map Statistics:\n{timing_stats}\n")
                if interval is not None:
                    f.write(f"\nInterval Map Statistics:\n{interval_stats}\n")
            print(f"[SAVE] Variance statistics saved: {stats_path}")
        plt.close()
    except Exception as e:
        print(f"[ERROR] Timing map visualization failed: {e}")
        plt.close('all')

# ================== New Function: Save Map Statistics to TXT ==================
def save_map_statistics_to_txt(spike_info, epoch, save_dir: Path, sample_idx: int = 0):
    """✅ Records variance, mean, std, min, max of timing_map and interval_map, and firing_rate to txt file"""
    try:
        epoch_str = _safe_epoch_format(epoch)
        stats_path = save_dir / f"map_statistics_epoch_{epoch_str}.txt"
        os.makedirs(os.path.dirname(stats_path), exist_ok=True)
        with open(stats_path, 'w') as f:
            f.write(f"Epoch: {epoch_str}\n")
            f.write(f"Sample Index: {sample_idx}\n\n")
            # Timing Map Statistics
            if hasattr(spike_info, 'timing_map') and spike_info.timing_map is not None:
                timing = spike_info.timing_map[sample_idx].detach().cpu().numpy()
                timing_var = np.var(timing)
                timing_mean = np.mean(timing)
                timing_std = np.std(timing)
                timing_min = np.min(timing)
                timing_max = np.max(timing)
                f.write("Timing Map Statistics:\n")
                f.write(f"Variance: {timing_var:.4f}\n")
                f.write(f"Mean: {timing_mean:.4f}\n")
                f.write(f"Std: {timing_std:.4f}\n")
                f.write(f"Min: {timing_min:.4f}\n")
                f.write(f"Max: {timing_max:.4f}\n\n")
            else:
                f.write("Timing Map: Not available\n\n")
            # Interval Map Statistics
            if hasattr(spike_info, 'interval_map') and spike_info.interval_map is not None:
                interval = spike_info.interval_map[sample_idx].detach().cpu().numpy()
                interval_var = np.var(interval)
                interval_mean = np.mean(interval)
                interval_std = np.std(interval)
                interval_min = np.min(interval)
                interval_max = np.max(interval)
                f.write("Interval Map Statistics:\n")
                f.write(f"Variance: {interval_var:.4f}\n")
                f.write(f"Mean: {interval_mean:.4f}\n")
                f.write(f"Std: {interval_std:.4f}\n")
                f.write(f"Min: {interval_min:.4f}\n")
                f.write(f"Max: {interval_max:.4f}\n\n")
            else:
                f.write("Interval Map: Not available\n\n")
            # Firing Rate Statistics
            if hasattr(spike_info, 'firing_rate') and spike_info.firing_rate is not None:
                firing = spike_info.firing_rate[sample_idx].detach().cpu().numpy()
                firing_mean = np.mean(firing)
                firing_std = np.std(firing)
                firing_min = np.min(firing)
                firing_max = np.max(firing)
                firing_sparsity = (firing == 0).mean()
                f.write("Firing Rate Statistics:\n")
                f.write(f"Mean: {firing_mean:.4f}\n")
                f.write(f"Std: {firing_std:.4f}\n")
                f.write(f"Min: {firing_min:.4f}\n")
                f.write(f"Max: {firing_max:.4f}\n")
                f.write(f"Sparsity: {firing_sparsity:.2%}\n\n")
            else:
                f.write("Firing Rate: Not available\n\n")
        print(f"[INFO] ✅ Map statistics saved to: {stats_path}")
    except Exception as e:
        print(f"[ERROR] ❌ Failed to save map statistics: {e}")

# ================== STRAW 전용 시각화 함수들 (수정된 버전) ==================
def comprehensive_snn_visualization(model, input_data, epoch, output_dir: str, rank: int = 0):
    """✅ STRAW 전용 종합 시각화 - 모든 새로운 기능 포함"""
    if rank != 0:
        return
    epoch_str = _safe_epoch_format(epoch)
    print(f"[INFO] 🎨 Starting comprehensive STRAW visualization for epoch {epoch}")
    try:
        save_dir = Path(output_dir) / "visualizations"
        save_dir.mkdir(exist_ok=True, parents=True)
        # 1. 입력 프레임 시각화
        _visualize_input_frames(input_data, epoch, save_dir)
        # 2. MSP 어텐션 맵 시각화 (새로 추가)
        visualize_msp_attention_maps(model, input_data, epoch, save_dir)
        # 3. SC top-k 마스크 시각화 (새로 추가)
        visualize_sc_topk_masks(model, input_data, epoch, save_dir)
        # 4. 기존 어텐션 맵 시각화 (개선된 버전)
        _visualize_attention_maps_straw_specific(model, input_data, epoch, save_dir)
        # 5. 향상된 Firing maps 시각화
        _visualize_firing_maps_straw_enhanced(model, input_data, epoch, save_dir)
        # 6. 3D 스파이크 이벤트 시각화 (새로 추가)
        _visualize_3d_spike_events_straw(model, input_data, epoch, save_dir)
        # 7. 새로 추가: Map statistics 저장
        model.eval()
        with torch.no_grad():
            if hasattr(model, 'forward_with_info'):
                logits, spike_info = model.forward_with_info(input_data)
            else:
                logits = model(input_data)
                spike_info = None
        if spike_info is not None:
            save_map_statistics_to_txt(spike_info, epoch, save_dir)
        # 8. 요약 리포트 생성
        _create_summary_report(epoch, save_dir)
        if SPIKINGJELLY_FUNCTIONAL_AVAILABLE:
            functional.reset_net(model)
        print(f"[INFO] ✅ Comprehensive STRAW visualization completed for epoch {epoch}")
    except Exception as e:
        print(f"[ERROR] ❌ Comprehensive STRAW visualization failed: {e}")
        import traceback
        traceback.print_exc()

def _visualize_input_frames(input_data: torch.Tensor, epoch, save_dir: Path, augmented_data: torch.Tensor = None):
    """✅ 입력 프레임 시각화 - 원본과 증강된 프레임 비교"""
    try:
        epoch_str = _safe_epoch_format(epoch)
        if input_data.dim() != 5:
            print(f"[WARNING] Input visualization requires 5D tensor, got {input_data.shape}")
            return
        data = input_data[0].cpu().numpy()
        T, C, H, W = data.shape
        selected_frames = np.linspace(0, T-1, min(8, T), dtype=int)
        # 증강 데이터가 있으면 shape 체크 및 numpy 변환
        if augmented_data is not None:
            if augmented_data.dim() != 5:
                print(f"[WARNING] Augmented data visualization requires 5D tensor, got {augmented_data.shape}")
                augmented_data = None
            else:
                augmented_np = augmented_data[0].cpu().numpy()
                if augmented_np.shape != data.shape:
                    print(f"[WARNING] Shape mismatch: original {data.shape}, augmented {augmented_np.shape}")
                    augmented_data = None
        else:
            augmented_np = None
        # 레이아웃 결정: 증강 데이터가 있으면 4행 2열, 없으면 2행 4열
        if augmented_np is not None:
            fig, axes = plt.subplots(4, 2, figsize=(8, 16))
            selected_frames = selected_frames[:4]  # 4개 프레임만 선택
        else:
            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
            selected_frames = selected_frames[:8]  # 8개 프레임 선택
        axes = axes.flatten()
        # 원본 데이터 시각화
        for i, frame_idx in enumerate(selected_frames):
            if augmented_np is not None:
                ax = axes[i * 2]  # 왼쪽 열
            else:
                ax = axes[i]
            frame_data = data[frame_idx]
            if C == 2:  # DVS 데이터
                rgb_frame = np.zeros((H, W, 3))
                rgb_frame[:, :, 0] = np.clip(frame_data[0], 0, 1)
                rgb_frame[:, :, 2] = np.clip(frame_data[1], 0, 1)
                ax.imshow(rgb_frame)
            else:
                ax.imshow(frame_data.mean(axis=0), cmap='gray')
            ax.set_title(f'Original Frame {frame_idx}/{T-1}')
            ax.axis('off')
        # 증강 데이터 시각화
        if augmented_np is not None:
            for i, frame_idx in enumerate(selected_frames):
                ax = axes[i * 2 + 1]  # 오른쪽 열
                frame_data = augmented_np[frame_idx]
                if C == 2:  # DVS 데이터
                    rgb_frame = np.zeros((H, W, 3))
                    rgb_frame[:, :, 0] = np.clip(frame_data[0], 0, 1)
                    rgb_frame[:, :, 2] = np.clip(frame_data[1], 0, 1)
                    ax.imshow(rgb_frame)
                else:
                    ax.imshow(frame_data.mean(axis=0), cmap='gray')
                ax.set_title(f'Augmented Frame {frame_idx}/{T-1}')
                ax.axis('off')
        # 제목 설정
        if augmented_np is not None:
            plt.suptitle(f'Original vs Augmented Data - Epoch {epoch}', fontsize=16)
        else:
            plt.suptitle(f'Input Data - Epoch {epoch}', fontsize=16)
        plt.tight_layout()
        save_path = save_dir / f"input_frames_epoch_{epoch_str}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"[INFO] ✅ Input frames saved: {save_path}")
    except Exception as e:
        print(f"[ERROR] ❌ Input frame visualization failed: {e}")
        plt.close('all')

def _visualize_attention_maps_straw_specific(model, input_data, epoch, save_dir: Path):
    """✅ 실제 패치 위치를 보존한 정확한 STRAW attention 시각화 (Top-k 선택 지원)"""
    try:
        model.eval()
        epoch_str = _safe_epoch_format(epoch)
        with torch.no_grad():
            # Forward pass
            if hasattr(model, 'forward_with_info'):
                logits, spike_info = model.forward_with_info(input_data)
            elif hasattr(model, 'module') and hasattr(model.module, 'forward_with_info'):
                logits, spike_info = model.module.forward_with_info(input_data)
            else:
                logits = model(input_data)
                spike_info = None
        # SC 모듈에서 attention 정보 추출
        sc_module = None
        if hasattr(model, 'sc'):
            sc_module = model.sc
        elif hasattr(model, 'module') and hasattr(model.module, 'sc'):
            sc_module = model.module.sc
        attention_data = []
        input_size = (input_data.shape[-2], input_data.shape[-1])  # 실제 입력 크기
        if sc_module is not None:
            # ① Sparse attention (priority 기반)
            if hasattr(sc_module, 'attention_weights') and sc_module.attention_weights is not None:
                attn_w = sc_module.attention_weights.detach().cpu()
                # Spatial 정보 추출
                spatial_indices = None
                grid_size = None
                if hasattr(sc_module, 'get_spatial_visualization_info'):
                    vis_info = sc_module.get_spatial_visualization_info()
                    if vis_info:
                        spatial_indices = vis_info.get('spatial_indices', None)
                        grid_size = vis_info.get('original_grid_size', None)
                # 대안: 직접 속성 확인
                if spatial_indices is None and hasattr(sc_module, 'selected_indices'):
                    spatial_indices = sc_module.selected_indices
                if grid_size is None and hasattr(sc_module, 'original_grid'):
                    grid_size = sc_module.original_grid
                attention_data.append({
                    'name': 'SC_Sparse_Attention_Priority',
                    'weights': attn_w,
                    'type': 'sparse_priority',
                    'spatial_indices': spatial_indices,
                    'grid_size': grid_size,
                    'input_size': input_size
                })
            # ② Multi-head attention (패치 기반)
            if hasattr(sc_module, 'get_last_attention_scores'):
                layer_scores = sc_module.get_last_attention_scores()
                for i, scores in enumerate(layer_scores):
                    if scores is not None:
                        patch_scores = _extract_patch_attention_scores(scores, method='mean')
                        if patch_scores is not None:
                            # Top-k 선택 인덱스 추출 (모델에 따라 조정 필요)
                            selected_indices = None
                            if hasattr(sc_module, 'selected_indices'):
                                selected_indices = sc_module.selected_indices.cpu().numpy()
                            attention_data.append({
                                'name': f'SC_Layer_{i+1}_Patch_Attention',
                                'weights': patch_scores.detach().cpu(),
                                'type': 'patch_based',
                                'input_size': input_size,
                                'selected_indices': selected_indices
                            })
        # 시각화
        num_attn = len(attention_data)
        if num_attn == 0:
            print("[WARNING] No attention data found")
            return
        cols = min(3, num_attn)
        rows = (num_attn + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 5))
        axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]
        for i, attn in enumerate(attention_data):
            ax = axes[i]
            w = attn['weights']
            attn_type = attn['type']
            if attn_type == 'sparse_priority':
                # ✅ Sparse attention의 정확한 위치 매핑
                vals = w[0, 0].numpy() if w.dim() == 3 else w[0].numpy()
                if attn['spatial_indices'] is not None and attn['grid_size'] is not None:
                    spatial_idx = attn['spatial_indices'][0].cpu().numpy() if attn['spatial_indices'].dim() > 1 else attn['spatial_indices'].cpu().numpy()
                    # ✅ 실제 위치 기반 매핑
                    spatial_map = _map_sparse_tokens_to_image(
                        vals, spatial_idx, attn['grid_size'], attn['input_size']
                    )
                    if spatial_map is not None:
                        im = ax.imshow(spatial_map, cmap='hot', interpolation='bilinear')
                        ax.set_title(f"{attn['name']}\n(Real Image Position)")
                        ax.set_xlabel('Width (pixels)')
                        ax.set_ylabel('Height (pixels)')
                        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    else:
                        ax.hist(vals, bins=20, alpha=0.7, color='red')
                        ax.set_title(f"{attn['name']} (Distribution)")
                else:
                    ax.hist(vals, bins=20, alpha=0.7, color='red')
                    ax.set_title(f"{attn['name']} (Distribution)")
            elif attn_type == 'patch_based':
                # ✅ 패치 기반 attention의 강제 2D 매핑 (top-k 지원)
                patch_scores = w[0].numpy()
                selected_indices = attn.get('selected_indices', None)
                # 강제 2D 매핑 함수 호출
                spatial_map = _map_patches_to_image_positions(patch_scores, attn['input_size'], 8)  # patch_size=8 가정
                im = ax.imshow(spatial_map, cmap='viridis', interpolation='bilinear')
                ax.set_title(f"{attn['name']}\n(Forced 2D Real Position)")
                ax.set_xlabel('Width (pixels)')
                ax.set_ylabel('Height (pixels)')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.grid(True, alpha=0.3)
        # 빈 subplot 숨김
        for j in range(len(attention_data), len(axes)):
            axes[j].axis('off')
        plt.suptitle(f'STRAW Attention Maps (Real Position Preserved) - Epoch {epoch}', fontsize=16)
        plt.tight_layout()
        save_path = save_dir / f"straw_attention_maps_epoch_{epoch_str}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"[INFO] ✅ STRAW attention maps saved: {save_path}")
    except Exception as e:
        print(f"[ERROR] ❌ STRAW attention visualization failed: {e}")
        traceback.print_exc()
        plt.close('all')

def _visualize_firing_maps_straw_enhanced(model, input_data, epoch, save_dir: Path):
    """✅ 향상된 STRAW firing maps 시각화"""
    try:
        epoch_str = _safe_epoch_format(epoch)
        model.eval()
        with torch.no_grad():
            if hasattr(model, 'forward_with_info'):
                logits, spike_info = model.forward_with_info(input_data)
            else:
                logits = model(input_data)
                spike_info = None
        if spike_info is None or not hasattr(spike_info, 'firing_rate') or spike_info.firing_rate is None:
            print("[WARNING] No firing rate information available")
            return
        firing_data = spike_info.firing_rate[0].detach().cpu().numpy()  # 첫 번째 샘플
        # Enhanced firing heatmap 생성
        save_path = save_dir / f"enhanced_firing_maps_epoch_{epoch_str}.png"
        create_enhanced_firing_heatmaps(firing_data, save_path)
    except Exception as e:
        print(f"[ERROR] ❌ Enhanced firing maps visualization failed: {e}")
        import traceback
        traceback.print_exc()
        plt.close('all')

def _visualize_3d_spike_events_straw(model, input_data, epoch, save_dir: Path):
    """✅ STRAW 3D 스파이크 이벤트 시각화"""
    try:
        epoch_str = _safe_epoch_format(epoch)
        # 입력 데이터를 3D 스파이크 이벤트로 시각화
        save_path = save_dir / f"3d_spike_events_epoch_{epoch_str}.png"
        visualize_3d_spike_events(input_data, save_path, sample_idx=0)
    except Exception as e:
        print(f"[ERROR] ❌ 3D spike events visualization failed: {e}")
        import traceback
        traceback.print_exc()
        plt.close('all')

def _create_summary_report(epoch, save_dir: Path):
    """✅ 시각화 요약 리포트 생성"""
    try:
        epoch_str = _safe_epoch_format(epoch)
        # 생성된 파일들 목록
        files = list(save_dir.glob(f"*epoch_{epoch_str}*"))
        # 요약 텍스트 생성
        summary_text = f"""
# STRAW Visualization Summary - Epoch {epoch}

## Generated Files:

"""
        for file_path in sorted(files):
            summary_text += f"- {file_path.name}\n"
        summary_text += f"""
## Visualization Components:
1. **Input Frames**: Original DVS event data visualization
2. **MSP Attention Maps**: Multi-scale patch attention 2D heatmaps
3. **SC Top-K Masks**: Sparse competitive selection visualization
4. **STRAW Attention Maps**: Real position-preserved attention visualization
5. **Enhanced Firing Maps**: Multiple colormap firing rate heatmaps
6. **3D Spike Events**: Spatiotemporal spike event visualization

Generated at: {epoch_str}
Total files: {len(files)}
"""
        # 요약 파일 저장
        summary_path = save_dir / f"summary_epoch_{epoch_str}.md"
        with open(summary_path, 'w') as f:
            f.write(summary_text)
        print(f"[INFO] ✅ Summary report saved: {summary_path}")
    except Exception as e:
        print(f"[ERROR] ❌ Summary report creation failed: {e}")

if __name__ == "__main__":
    print("✅ STRAW Visualization Module Loaded Successfully!")
