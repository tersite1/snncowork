import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import cv2
from typing import Tuple, Optional
import seaborn as sns

# 고급 라이브러리들 (있으면 사용, 없으면 기본값)
try:
    import scipy.ndimage as ndimage
    from scipy.interpolate import griddata
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("[WARNING] scipy not available, using basic interpolation")

try:
    import matplotlib.patches as patches
    from matplotlib.colors import LinearSegmentedColormap
    ADVANCED_MPL_AVAILABLE = True
except ImportError:
    ADVANCED_MPL_AVAILABLE = False

# ==================== 내부 헬퍼 함수들 (기존과 동일) ==================

def _to_cpu_array(x):
    """안전한 CPU 변환"""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x

def _normalize_data(data, low_percent=2, high_percent=98):
    """데이터 정규화 (기존과 동일)"""
    if isinstance(data, torch.Tensor):
        data = _to_cpu_array(data)
    
    if data.dtype == np.uint8:
        return data
    
    p_low, p_high = np.percentile(data, [low_percent, high_percent])
    if p_high <= p_low:
        p_low, p_high = data.min(), data.max()
    
    clipped = np.clip(data, p_low, p_high)
    normalized = (clipped - p_low) / (p_high - p_low + 1e-8)
    return (normalized * 255).astype(np.uint8)

def _smooth_data(data, smooth_factor=2.0):
    """스무싱 (scipy 있으면 고급, 없으면 기본)"""
    if SCIPY_AVAILABLE and len(data.shape) == 2:
        return ndimage.gaussian_filter(data, sigma=smooth_factor)
    else:
        # 기본 스무싱 (opencv 사용)
        if len(data.shape) == 2:
            kernel_size = int(smooth_factor * 2) + 1
            if kernel_size % 2 == 0:
                kernel_size += 1
            return cv2.GaussianBlur(data.astype(np.float32), (kernel_size, kernel_size), smooth_factor)
        return data

def _create_beautiful_colormap(name='fire'):
    """아름다운 컬러맵 (matplotlib 기본 호환)"""
    if not ADVANCED_MPL_AVAILABLE:
        return plt.cm.viridis
    
    if name == 'fire':
        colors = ['#000428', '#004e92', '#009ffd', '#00d2ff', '#ff6b6b', 
                 '#ff8e53', '#ff6b35', '#f7931e', '#ffdc00']
    elif name == 'ocean':
        colors = ['#0f3460', '#16537e', '#1e6091', '#266ba0', '#2e77b0', 
                 '#3680c1', '#3e8ad1', '#4693e2', '#4e9cf2', '#56a6ff']
    else:
        colors = ['#0d1421', '#1a237e', '#3949ab', '#5e35b1', '#8e24aa', 
                 '#d81b60', '#e53935', '#ff5722', '#ff9800', '#ffc107', '#ffeb3b']
    
    try:
        return LinearSegmentedColormap.from_list(name, colors, N=256)
    except:
        return plt.cm.viridis

# ==================== 기존 함수명 유지 + 내부 개선 ==================

def visualize_event_data_as_image(event_data: torch.Tensor, save_path: str = None, 
                                 sample_idx: int = 0, title: str = "DVS Event Data"):
    """DVS 이벤트 데이터 시각화 (기존 시그니처 유지, 내부 개선)"""
    try:
        if event_data.dim() == 5:  # [B, T, C, H, W]
            data = event_data[sample_idx].sum(dim=0)  # [C, H, W]
        elif event_data.dim() == 4:  # [B, C, H, W]
            data = event_data[sample_idx]  # [C, H, W]
        else:
            print(f"[ERROR] Unexpected data shape: {event_data.shape}")
            return None
        
        data_np = _to_cpu_array(data)
        
        # ✅ 개선된 시각화 (기존 로직 유지)
        if data_np.shape[0] == 2:
            on_events = data_np[1]   # ON 이벤트
            off_events = data_np[0]  # OFF 이벤트
            
            # ✅ 스무싱 적용
            on_events = _smooth_data(on_events, 1.0)
            off_events = _smooth_data(off_events, 1.0)
            
            # 정규화
            on_norm = on_events / (on_events.max() + 1e-8)
            off_norm = off_events / (off_events.max() + 1e-8)
            
            # ✅ 고품질 RGB 생성
            rgb_image = np.zeros((*on_events.shape, 3))
            rgb_image[:, :, 0] = on_norm      # Red for ON
            rgb_image[:, :, 2] = off_norm     # Blue for OFF
            rgb_image[:, :, 1] = (on_norm + off_norm) * 0.3  # Green mix
            
        else:
            grayscale = data_np[0] if data_np.shape[0] > 0 else data_np
            grayscale = _smooth_data(grayscale, 1.0)
            rgb_image = np.stack([grayscale] * 3, axis=-1)
            rgb_image = (rgb_image - rgb_image.min()) / (rgb_image.max() - rgb_image.min() + 1e-8)
        
        # ✅ 고급 스타일링 (선택적)
        try:
            plt.style.use('dark_background')
            fig, ax = plt.subplots(figsize=(8, 8), facecolor='black')
            ax.imshow(np.clip(rgb_image, 0, 1), interpolation='bilinear')
            ax.set_title(title, fontsize=16, fontweight='bold', color='white', pad=20)
            ax.axis('off')
            
            if ADVANCED_MPL_AVAILABLE:
                # 테두리 효과
                for spine in ax.spines.values():
                    spine.set_color('#333333')
                    spine.set_linewidth(2)
        except:
            # 기본 스타일로 폴백
            plt.figure(figsize=(8, 8))
            plt.imshow(np.clip(rgb_image, 0, 1))
            plt.title(title, fontsize=14, fontweight='bold')
            plt.axis('off')
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
            
        return rgb_image
        
    except Exception as e:
        print(f"[ERROR] Event data visualization failed: {e}")
        return None
    finally:
        plt.style.use('default')

def visualize_firing_map(firing_map, save_path=None, title="Firing Rate Map"):
    """발화율 맵 시각화 (기존 시그니처 유지, 내부 개선)"""
    try:
        fm_np = _to_cpu_array(firing_map)
        if fm_np.ndim == 3:
            fm_np = fm_np[0]
        
        # 데이터 정규화
        if fm_np.max() > fm_np.min():
            fm_norm = (fm_np - fm_np.min()) / (fm_np.max() - fm_np.min())
        else:
            fm_norm = fm_np
        
        # ✅ 스무싱 적용
        fm_smooth = _smooth_data(fm_norm, 1.5)
        
        # ✅ 고해상도 업스케일링 (scipy 있으면 고급, 없으면 opencv)
        if SCIPY_AVAILABLE and fm_smooth.shape[0] > 4 and fm_smooth.shape[1] > 4:
            h, w = fm_smooth.shape
            x = np.linspace(0, w-1, w)
            y = np.linspace(0, h-1, h)
            xx, yy = np.meshgrid(x, y)
            
            new_w, new_h = w * 3, h * 3
            new_x = np.linspace(0, w-1, new_w)
            new_y = np.linspace(0, h-1, new_h)
            new_xx, new_yy = np.meshgrid(new_x, new_y)
            
            points = np.column_stack((xx.flatten(), yy.flatten()))
            values = fm_smooth.flatten()
            fm_hires = griddata(points, values, (new_xx, new_yy), method='cubic', fill_value=0)
        else:
            # OpenCV 기본 업스케일링
            h, w = fm_smooth.shape
            fm_hires = cv2.resize(fm_smooth, (w*3, h*3), interpolation=cv2.INTER_CUBIC)
        
        # ✅ 아름다운 시각화
        try:
            plt.style.use('dark_background')
            fig, ax = plt.subplots(figsize=(8, 6), facecolor='black')
            cmap = _create_beautiful_colormap('fire')
            
            im = ax.imshow(fm_hires, cmap=cmap, interpolation='bilinear', aspect='auto')
            
            # 등고선 (scipy 있으면)
            if SCIPY_AVAILABLE and fm_hires.shape[0] > 10:
                try:
                    x = np.arange(fm_hires.shape[1])
                    y = np.arange(fm_hires.shape[0])
                    X, Y = np.meshgrid(x, y)
                    ax.contour(X, Y, fm_hires, levels=6, colors='white', alpha=0.3, linewidths=0.8)
                except:
                    pass
            
            ax.set_title(title, fontsize=16, fontweight='bold', color='white', pad=15)
            ax.set_xticks([])
            ax.set_yticks([])
            
            # 컬러바
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label('Firing Rate', fontsize=12, color='white')
            cbar.ax.tick_params(colors='white')
            
        except:
            # 기본 스타일로 폴백
            plt.figure(figsize=(8, 6))
            plt.imshow(fm_hires, cmap='hot', interpolation='bilinear')
            plt.title(title, fontsize=14, fontweight='bold')
            plt.colorbar(fraction=0.046, pad=0.04, label='Firing Rate')
            plt.axis('off')
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
            
    except Exception as e:
        print(f"[ERROR] Firing map visualization failed: {e}")
    finally:
        plt.style.use('default')

def extract_sc_attention_weights(model, spike_info):
    """SC attention weights 추출 (기존과 완전 동일)"""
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
            if spike_info.timing_map is not None:
                timing_weights = torch.softmax(-spike_info.timing_map * 2.0, dim=-1)
                return timing_weights.unsqueeze(1)
            else:
                B, N, C = spike_info.firing_rate.shape
                uniform_weights = torch.ones(B, 1, N, device=spike_info.firing_rate.device) / N
                return uniform_weights
        
    except Exception as e:
        print(f"[WARNING] SC attention extraction failed: {e}")
        B, N, C = spike_info.firing_rate.shape
        dummy_weights = torch.ones(B, 1, N, device=spike_info.firing_rate.device) / N
        return dummy_weights

def visualize_sc_attention_map(attention_weights: torch.Tensor, spike_info, 
                              save_path: str = None, sample_idx: int = 0):
    """SC 어텐션 맵 시각화 (기존 시그니처 유지, 내부 개선)"""
    try:
        if attention_weights is None:
            print("[WARNING] Attention weights is None")
            return
        
        attn_weights = _to_cpu_array(attention_weights)
        
        # 차원 처리 (기존과 동일)
        if attn_weights.ndim == 3:
            attn_weights = attn_weights[sample_idx, 0]
        elif attn_weights.ndim == 2:
            attn_weights = attn_weights[sample_idx]
        
        # 정규화 (기존과 동일)
        if attn_weights.sum() > 0:
            attn_weights = attn_weights / (attn_weights.sum() + 1e-8)
        else:
            attn_weights = np.ones_like(attn_weights) / len(attn_weights)
        
        N = len(attn_weights)
        sqrt_n = int(N ** 0.5)
        
        # ✅ 고급 스타일링 (기존 레이아웃 유지)
        try:
            plt.style.use('dark_background')
            fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='black')
            style_color = 'white'
        except:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            style_color = 'black'
        
        # 1. Grid Attention Map (개선)
        if sqrt_n * sqrt_n == N:
            attention_grid = attn_weights.reshape(sqrt_n, sqrt_n)
            
            # ✅ 스무싱 및 업스케일링
            smooth_attention = _smooth_data(attention_grid, 1.0)
            if smooth_attention.shape[0] > 4:
                smooth_attention = cv2.resize(smooth_attention, (sqrt_n*4, sqrt_n*4), 
                                            interpolation=cv2.INTER_CUBIC)
            
            cmap = _create_beautiful_colormap('fire')
            im1 = axes[0].imshow(smooth_attention, cmap=cmap, interpolation='bilinear')
            
            # 등고선 (선택적)
            if SCIPY_AVAILABLE and smooth_attention.shape[0] > 8:
                try:
                    x = np.arange(smooth_attention.shape[1])
                    y = np.arange(smooth_attention.shape[0])
                    X, Y = np.meshgrid(x, y)
                    axes[0].contour(X, Y, smooth_attention, levels=5, colors=style_color, alpha=0.3)
                except:
                    pass
            
            axes[0].set_title('Attention Map', fontsize=14, color=style_color)
            plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
        else:
            axes[0].text(0.5, 0.5, f'Cannot reshape {N}\nto square grid', 
                        ha='center', va='center', transform=axes[0].transAxes, color=style_color)
            axes[0].set_title('Attention Map', fontsize=14, color=style_color)
        
        axes[0].axis('off')
        
        # 2. 분포 히스토그램 (개선)
        n_bins = 20
        counts, bins, patches = axes[1].hist(attn_weights, bins=n_bins, alpha=0.8, 
                                           edgecolor=style_color, linewidth=1)
        
        # ✅ 그라디언트 컬러
        cmap = _create_beautiful_colormap('ocean')
        for i, patch in enumerate(patches):
            try:
                patch.set_facecolor(cmap(i / len(patches)))
            except:
                patch.set_facecolor(plt.cm.viridis(i / len(patches)))
        
        # 평균선
        mean_val = attn_weights.mean()
        axes[1].axvline(mean_val, color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {mean_val:.4f}')
        
        axes[1].set_xlabel('Attention Weight', fontsize=12, color=style_color)
        axes[1].set_ylabel('Frequency', fontsize=12, color=style_color)
        axes[1].set_title('Distribution', fontsize=14, color=style_color)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # 3. 통계 (기존과 동일)
        axes[2].axis('off')
        stats_text = f"""Attention Statistics:

Patches: {len(attn_weights)}
Mean: {attn_weights.mean():.4f}
Std: {attn_weights.std():.4f}
Max: {attn_weights.max():.4f}
Entropy: {-np.sum(attn_weights * np.log(attn_weights + 1e-8)):.4f}
"""
        
        axes[2].text(0.1, 0.5, stats_text, transform=axes[2].transAxes,
                    fontsize=11, verticalalignment='center', fontfamily='monospace',
                    color=style_color,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="gray", alpha=0.3))
        axes[2].set_title('Statistics', fontsize=14, color=style_color)
        
        plt.suptitle('SC Attention Analysis', fontsize=16, fontweight='bold', color=style_color)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
            
    except Exception as e:
        print(f"[ERROR] SC attention visualization failed: {e}")
        plt.close('all')
    finally:
        plt.style.use('default')

def visualize_timing_map(spike_info, save_path=None, sample_idx=0, title="Spike Timing Map"):
    """타이밍 맵 시각화 (기존 시그니처 유지, 내부 개선)"""
    try:
        if spike_info.timing_map is None:
            print("[WARNING] No timing map available")
            return
        
        timing = _to_cpu_array(spike_info.timing_map[sample_idx])
        N = len(timing)
        sqrt_n = int(N ** 0.5)
        
        # ✅ 고급 스타일링
        try:
            plt.style.use('dark_background')
            fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor='black')
            style_color = 'white'
        except:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            style_color = 'black'
        
        if sqrt_n * sqrt_n == N:
            # 1. 타이밍 맵 (스무스)
            timing_map = timing.reshape(sqrt_n, sqrt_n)
            smooth_timing = _smooth_data(timing_map, 1.0)
            
            # 업스케일링
            if smooth_timing.shape[0] > 4:
                smooth_timing = cv2.resize(smooth_timing, (sqrt_n*3, sqrt_n*3), 
                                         interpolation=cv2.INTER_CUBIC)
            
            im1 = axes[0].imshow(smooth_timing, cmap='plasma', interpolation='bilinear')
            axes[0].set_title('Spike Timing (Smooth)', fontsize=14, color=style_color)
            axes[0].axis('off')
            plt.colorbar(im1, ax=axes[0], label='Time Step')
            
            # 2. 타이밍 우선순위
            timing_priority = np.exp(-timing / 3.0)
            priority_map = timing_priority.reshape(sqrt_n, sqrt_n)
            smooth_priority = _smooth_data(priority_map, 1.0)
            
            if smooth_priority.shape[0] > 4:
                smooth_priority = cv2.resize(smooth_priority, (sqrt_n*3, sqrt_n*3), 
                                           interpolation=cv2.INTER_CUBIC)
            
            cmap = _create_beautiful_colormap('ocean')
            im2 = axes[1].imshow(smooth_priority, cmap=cmap, interpolation='bilinear')
            axes[1].set_title('Timing Priority', fontsize=14, color=style_color)
            axes[1].axis('off')
            plt.colorbar(im2, ax=axes[1], label='Priority')
            
        else:
            # 1D 히스토그램
            axes[0].hist(timing, bins=20, alpha=0.7, color='orange', edgecolor=style_color)
            axes[0].set_xlabel('Spike Time', color=style_color)
            axes[0].set_ylabel('Count', color=style_color)
            axes[0].set_title('Timing Distribution', color=style_color)
            axes[0].grid(True, alpha=0.3)
            
            timing_priority = np.exp(-timing / 3.0)
            axes[1].hist(timing_priority, bins=20, alpha=0.7, color='green', edgecolor=style_color)
            axes[1].set_xlabel('Priority', color=style_color)
            axes[1].set_ylabel('Count', color=style_color)
            axes[1].set_title('Priority Distribution', color=style_color)
            axes[1].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16, fontweight='bold', color=style_color)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
            
    except Exception as e:
        print(f"[ERROR] Timing map visualization failed: {e}")
    finally:
        plt.style.use('default')

def visualize_spike_history(spike_info, save_path=None, sample_idx=0, title="Spike History"):
    """스파이크 히스토리 시각화 (기존 시그니처 유지, 내부 개선)"""
    try:
        if spike_info.spike_history is None:
            print("[WARNING] No spike history available")
            return
        
        T, B, C, H, W = spike_info.spike_history.shape
        spike_history = _to_cpu_array(spike_info.spike_history[:, sample_idx])
        
        total_spikes_per_time = spike_history.sum(axis=(1, 2, 3))
        
        # ✅ 고급 스타일링
        try:
            plt.style.use('dark_background')
            fig, axes = plt.subplots(2, 2, figsize=(12, 10), facecolor='black')
            style_color = 'white'
        except:
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            style_color = 'black'
        
        # 1. 시간에 따른 총 스파이크
        axes[0, 0].plot(total_spikes_per_time, linewidth=2, color='cyan')
        axes[0, 0].fill_between(range(len(total_spikes_per_time)), total_spikes_per_time, 
                               alpha=0.3, color='cyan')
        axes[0, 0].set_xlabel('Time Step', color=style_color)
        axes[0, 0].set_ylabel('Total Spikes', color=style_color)
        axes[0, 0].set_title('Spike Activity Over Time', color=style_color)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2-4. 특정 시간들의 스파이크 맵 (스무싱 적용)
        time_points = [0, T//2, T-1]
        positions = [(0, 1), (1, 0), (1, 1)]
        
        for i, (t, pos) in enumerate(zip(time_points, positions)):
            if i < 3:
                spike_map = spike_history[t].sum(axis=0)  # [H, W]
                smooth_spike_map = _smooth_data(spike_map, 1.0)
                
                cmap = _create_beautiful_colormap(['fire', 'ocean', 'beautiful'][i])
                im = axes[pos].imshow(smooth_spike_map, cmap=cmap, interpolation='bilinear')
                axes[pos].set_title(f'Spikes at t={t}', color=style_color)
                axes[pos].axis('off')
                plt.colorbar(im, ax=axes[pos], fraction=0.046, pad=0.04)
        
        plt.suptitle(title, fontsize=16, fontweight='bold', color=style_color)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
            
    except Exception as e:
        print(f"[ERROR] Spike history visualization failed: {e}")
    finally:
        plt.style.use('default')

def visualize_multi_scale_features(mapping_info, save_path=None, title="Multi-Scale Features"):
    """멀티스케일 특징 시각화 (기존 시그니처 유지, 내부 개선)"""
    try:
        if 'multi_scale_spike_infos' not in mapping_info:
            print("[WARNING] No multi-scale info available")
            return
        
        multi_scale_infos = mapping_info['multi_scale_spike_infos']
        num_scales = len(multi_scale_infos)
        
        # ✅ 고급 스타일링
        try:
            plt.style.use('dark_background')
            fig, axes = plt.subplots(2, num_scales, figsize=(5*num_scales, 10), facecolor='black')
            style_color = 'white'
        except:
            fig, axes = plt.subplots(2, num_scales, figsize=(5*num_scales, 10))
            style_color = 'black'
        
        if num_scales == 1:
            axes = axes.reshape(2, 1)
        
        colormaps = ['fire', 'ocean', 'beautiful']
        
        for i, info in enumerate(multi_scale_infos):
            if info.firing_rate is not None:
                B, N, C = info.firing_rate.shape
                sqrt_n = int(N ** 0.5)
                
                if sqrt_n * sqrt_n == N:
                    # Firing rate map (스무싱)
                    firing_map = _to_cpu_array(info.firing_rate[0].mean(dim=1).view(sqrt_n, sqrt_n))
                    smooth_firing = _smooth_data(firing_map, 1.0)
                    
                    cmap = _create_beautiful_colormap(colormaps[i % len(colormaps)])
                    im1 = axes[0, i].imshow(smooth_firing, cmap=cmap, interpolation='bilinear')
                    axes[0, i].set_title(f'Scale {i+1} Firing Rate', color=style_color)
                    axes[0, i].axis('off')
                    plt.colorbar(im1, ax=axes[0, i], fraction=0.046, pad=0.04)
                    
                    # Timing map (if available)
                    if info.timing_map is not None:
                        timing = _to_cpu_array(info.timing_map[0])
                        if len(timing) == N:
                            timing_map = timing.reshape(sqrt_n, sqrt_n)
                            smooth_timing = _smooth_data(timing_map, 1.0)
                            
                            im2 = axes[1, i].imshow(smooth_timing, cmap='plasma', interpolation='bilinear')
                            axes[1, i].set_title(f'Scale {i+1} Timing', color=style_color)
                            axes[1, i].axis('off')
                            plt.colorbar(im2, ax=axes[1, i], fraction=0.046, pad=0.04)
                        else:
                            axes[1, i].text(0.5, 0.5, 'Timing\nN/A', ha='center', va='center', 
                                           transform=axes[1, i].transAxes, color=style_color)
                    else:
                        axes[1, i].text(0.5, 0.5, 'No Timing\nData', ha='center', va='center', 
                                       transform=axes[1, i].transAxes, color=style_color)
                else:
                    axes[0, i].text(0.5, 0.5, f'Scale {i+1}\nN={N}', ha='center', va='center', 
                                   transform=axes[0, i].transAxes, color=style_color)
                    axes[1, i].text(0.5, 0.5, 'Cannot\nReshape', ha='center', va='center', 
                                   transform=axes[1, i].transAxes, color=style_color)
            else:
                axes[0, i].text(0.5, 0.5, f'Scale {i+1}\nNo Data', ha='center', va='center', 
                               transform=axes[0, i].transAxes, color=style_color)
                axes[1, i].text(0.5, 0.5, 'No Data', ha='center', va='center', 
                               transform=axes[1, i].transAxes, color=style_color)
        
        plt.suptitle(title, fontsize=16, fontweight='bold', color=style_color)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
            
    except Exception as e:
        print(f"[ERROR] Multi-scale visualization failed: {e}")
    finally:
        plt.style.use('default')

def comprehensive_snn_visualization(model, x, epoch, output_dir, rank=0):
    """통합 SNN 시각화 (기존 시그니처 유지, 내부 개선)"""
    if rank != 0:
        return
    
    try:
        viz_dir = os.path.join(output_dir, 'visualizations')
        os.makedirs(viz_dir, exist_ok=True)
        
        model.eval()
        with torch.no_grad():
            # DVS 이벤트 시각화 (개선)
            visualize_event_data_as_image(
                x[:1],
                save_path=os.path.join(viz_dir, f"input_events_epoch_{epoch}.png"),
                title=f"DVS Input Events - Epoch {epoch}"
            )
            
            # 모델 Forward
            try:
                if hasattr(model, 'module'):
                    logits, spike_info = model.module.forward_with_info(x[:1])
                else:
                    logits, spike_info = model.forward_with_info(x[:1])
                
                # Firing Rate Map (개선)
                if spike_info.firing_rate is not None:
                    B, N, C = spike_info.firing_rate.shape
                    sqrt_n = int(N ** 0.5)
                    if sqrt_n * sqrt_n == N:
                        firing_map = spike_info.firing_rate[0].mean(dim=1).view(sqrt_n, sqrt_n)
                        visualize_firing_map(
                            firing_map,
                            save_path=os.path.join(viz_dir, f"firing_map_epoch_{epoch}.png"),
                            title=f"Firing Rate Map - Epoch {epoch}"
                        )
                
                # Attention Map (개선)
                attention_weights = extract_sc_attention_weights(model, spike_info)
                if attention_weights is not None:
                    visualize_sc_attention_map(
                        attention_weights,
                        spike_info,
                        save_path=os.path.join(viz_dir, f"attention_map_epoch_{epoch}.png"),
                        sample_idx=0
                    )
                
                # Timing Map (개선)
                visualize_timing_map(
                    spike_info,
                    save_path=os.path.join(viz_dir, f"timing_map_epoch_{epoch}.png"),
                    sample_idx=0,
                    title=f"Spike Timing Map - Epoch {epoch}"
                )
                
                # Spike History (개선)
                visualize_spike_history(
                    spike_info,
                    save_path=os.path.join(viz_dir, f"spike_history_epoch_{epoch}.png"),
                    sample_idx=0,
                    title=f"Spike History - Epoch {epoch}"
                )
                
            except Exception as e:
                print(f"[WARNING] Model forward visualization failed: {e}")
        
        model.train()
        print(f"[INFO] 🎨 Enhanced SNN visualization saved for epoch {epoch}")
        
    except Exception as e:
        print(f"[WARNING] Comprehensive visualization failed: {e}")

# ==================== 호환성 체크 ====================
if __name__ == "__main__":
    print("🎨 Enhanced STRAW Visualization Module Loaded")
    print("✨ Features: Gaussian smoothing, high-res interpolation, beautiful styling")
    print("🔧 Compatibility: All existing function signatures preserved")
    print(f"📦 Dependencies: scipy={SCIPY_AVAILABLE}, advanced_mpl={ADVANCED_MPL_AVAILABLE}")
