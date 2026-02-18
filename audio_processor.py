import numpy as np
from moviepy import AudioFileClip, CompositeAudioClip, afx
from moviepy.audio.fx import AudioLoop
import os
import glob
import random
import traceback
from smart_audio_processor import SmartAudioProcessor
from logger_config import get_logger

logger = get_logger(__name__)


# 在现有 audio_processor.py 基础上添加智能分析
def analyze_bgm_structure(bgm_file, target_duration, config):
    """
    BGM智能分析 - 扩展现有mix_audio_with_bgm功能
    在现有随机选择基础上添加智能选择
    """
    logger.debug(f"开始分析BGM结构: {os.path.basename(bgm_file)}, 目标时长: {target_duration:.2f}秒")
    try:
        import librosa

        # 加载音频进行分析
        y, sr = librosa.load(bgm_file)
        logger.debug(f"BGM加载成功: 时长={len(y)/sr:.2f}秒, 采样率={sr}Hz")

        # 节拍检测
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        logger.debug(f"BGM节拍分析: 速度={tempo:.1f}BPM, 节拍数={len(beats)}")

        # 找到最佳起始点（避免在音乐中间开始）
        # 简单实现：选择靠近开头或结构重复的位置
        best_start = 0  # 默认从开头开始

        # 如果音乐足够长，尝试找到副歌部分
        if len(y) / sr > target_duration * 2:
            # 简单的重复检测
            segment_length = int(sr * 30)  # 30秒段落
            segments = [y[i:i + segment_length] for i in range(0, len(y) - segment_length, segment_length)]

            # 找相似度较高的段落（副歌通常重复）
            if len(segments) >= 2:
                best_start = segment_length  # 选择第二段开始

        logger.debug(f"BGM最佳起始时间: {best_start/sr:.2f}秒")
        return best_start / sr  # 返回秒数

    except ImportError:
        logger.error("未安装librosa，使用简单选择策略")
        return 0  # 回退到从头开始


def mix_with_smart_bgm(original_audio_file, output_audio_file, config, smart_bgm_file):
    """使用智能生成的BGM进行混合"""
    import time
    start_time = time.time()
    
    try:
        logger.info(f"使用智能BGM: {os.path.basename(smart_bgm_file)}")
        logger.debug(f"原始音频: {os.path.basename(original_audio_file)}")
        logger.debug(f"输出文件: {os.path.basename(output_audio_file)}")

        # 使用安全的资源管理器
        try:
            from media_manager import managed_audio_clip
            
            with managed_audio_clip(original_audio_file) as original_audio, \
                 managed_audio_clip(smart_bgm_file) as bgm_audio:
                
                # 获取音频信息
                original_duration = original_audio.duration
                bgm_duration = bgm_audio.duration
                logger.debug(f"音频时长 - 原始: {original_duration:.2f}秒, 智能 BGM: {bgm_duration:.2f}秒")
                
                # 调整音量
                original_volume = config.get("original_volume", 1.0)
                bgm_volume = config.get("smart_bgm_volume", config.get("bgm_volume", 0.3))
                logger.debug(f"音量设置 - 原始: {original_volume}, 智能 BGM: {bgm_volume}")

                processed_original = original_audio
                processed_bgm = bgm_audio
                
                if bgm_volume != 1.0:
                    processed_bgm = bgm_audio.with_effects([afx.MultiplyVolume(bgm_volume)])
                if original_volume != 1.0:
                    processed_original = original_audio.with_effects([afx.MultiplyVolume(original_volume)])

                # 混合
                logger.debug("开始混合音频和BGM")
                mixed_audio = CompositeAudioClip([processed_original, processed_bgm])
                mixed_audio = mixed_audio.with_duration(original_audio.duration)
                logger.debug(f"混合后音频时长: {mixed_audio.duration:.2f}秒")

                try:
                    # 输出
                    logger.debug("开始导出混合音频")
                    mixed_audio.write_audiofile(output_audio_file, codec="libmp3lame", bitrate="192k", logger="bar")
                    elapsed_time = time.time() - start_time
                    logger.info(f"智能BGM混合完成: {output_audio_file} (耗时: {elapsed_time:.2f}秒)")
                    return output_audio_file
                finally:
                    # 确保混合音频被清理
                    if mixed_audio:
                        try:
                            mixed_audio.close()
                        except:
                            pass
        
        except ImportError:
            # 回退到原始方法（保持兼容性）
            original_audio = None
            bgm_audio = None
            mixed_audio = None
            try:
                # 加载音频
                original_audio = AudioFileClip(original_audio_file)
                bgm_audio = AudioFileClip(smart_bgm_file)

                # 调整音量
                original_volume = config.get("original_volume", 1.0)
                bgm_volume = config.get("smart_bgm_volume", config.get("bgm_volume", 0.3))

                if bgm_volume != 1.0:
                    bgm_audio = bgm_audio.with_effects([afx.MultiplyVolume(bgm_volume)])
                if original_volume != 1.0:
                    original_audio = original_audio.with_effects([afx.MultiplyVolume(original_volume)])

                # 混合
                mixed_audio = CompositeAudioClip([original_audio, bgm_audio])
                mixed_audio = mixed_audio.with_duration(original_audio.duration)

                # 输出
                mixed_audio.write_audiofile(output_audio_file, codec="libmp3lame", bitrate="192k", logger="bar")

                logger.info(f"智能BGM混合完成: {output_audio_file}")
                return output_audio_file
            
            finally:
                # 确保所有资源被清理
                for clip in [original_audio, bgm_audio, mixed_audio]:
                    if clip:
                        try:
                            clip.close()
                        except:
                            pass

    except Exception as e:
        logger.error(f"智能BGM混合失败: {e}")
        # 回退到传统方式
        return None

def mix_audio_with_smart_bgm(main_audio_path, output_path, config, smart_bgm_path=None):
    """混合音频与智能BGM"""
    try:
        if not smart_bgm_path:
            # 回退到原有的BGM混合逻辑
            return mix_audio_with_bgm(main_audio_path, output_path, config)

        logger.info(f"使用智能BGM混合音频...")

        from pydub import AudioSegment

        # 加载主音频
        main_audio = AudioSegment.from_file(main_audio_path)

        # 加载智能BGM
        bgm_audio = AudioSegment.from_file(smart_bgm_path)

        # 调整BGM长度匹配主音频
        if len(bgm_audio) > len(main_audio):
            bgm_audio = bgm_audio[:len(main_audio)]
        elif len(bgm_audio) < len(main_audio):
            # 循环播放BGM直到匹配长度
            loops_needed = len(main_audio) // len(bgm_audio) + 1
            bgm_audio = bgm_audio * loops_needed
            bgm_audio = bgm_audio[:len(main_audio)]

        # 调整BGM音量
        bgm_volume = config.get('smart_bgm_volume', 0.12)
        bgm_audio = bgm_audio + (20 * np.log10(bgm_volume))  # 转换为dB

        # 混合音频
        mixed_audio = main_audio.overlay(bgm_audio)

        # 导出
        mixed_audio.export(output_path, format="mp3")

        logger.info(f"智能BGM混合完成: {os.path.basename(output_path)}")
        return output_path

    except Exception as e:
        logger.error(f"智能BGM混合失败: {e}")
        # 回退到原有逻辑
        return mix_audio_with_bgm(main_audio_path, output_path, config)


def mix_audio_with_bgm(original_audio_file, output_audio_file, config):
    """
    将原始音频与BGM混合 (MoviePy 2.x版本)

    参数:
        original_audio_file: 原始音频文件路径
        output_audio_file: 输出混合后的音频文件路径
        config: 配置参数

    返回:
        成功时返回混合后的音频文件路径，失败时返回原始音频文件路径
    """
    try:
        logger.info("开始混合音频与BGM...")

        from moviepy import AudioFileClip, CompositeAudioClip, afx
        from moviepy.audio.fx import AudioLoop

        # === 新增：智能BGM替换检查（在传统逻辑之前） ===
        smart_bgm_enabled = config.get('smart_bgm', {}).get('enabled', False)
        if smart_bgm_enabled and config.get('smart_bgm', {}).get('replace_original_bgm', False):
            logger.info("尝试使用智能BGM替换传统BGM...")
            try:
                processor = SmartAudioProcessor(config.get('smart_bgm', {}))

                # 获取音频时长（使用安全的资源管理）
                try:
                    from media_manager import managed_audio_clip
                    with managed_audio_clip(original_audio_file) as temp_audio:
                        duration = temp_audio.duration
                except ImportError:
                    temp_audio = None
                    try:
                        temp_audio = AudioFileClip(original_audio_file)
                        duration = temp_audio.duration
                    finally:
                        if temp_audio:
                            temp_audio.close()

                # 智能生成BGM
                smart_bgm_file = processor.process_smart_bgm(
                    target_duration=duration,
                    domain=config.get('domain', 'general')
                )

                if smart_bgm_file:
                    # 这里需要实现智能BGM的混合逻辑
                    return mix_with_smart_bgm(original_audio_file, output_audio_file, config, smart_bgm_file)
            except Exception as e:
                logger.error(f"智能BGM失败，使用传统BGM: {e}")

        # 检查是否启用BGM
        if not config.get("use_bgm", True):
            logger.warning("BGM功能已禁用，将使用原始音频")
            return original_audio_file

        # 获取BGM文件夹路径
        bgm_folder = os.path.join(config.get("project_dir", "."), config.get("bgm_folder", "bgm"))
        if not os.path.isdir(bgm_folder):
            logger.warning(f"警告: BGM文件夹不存在: {bgm_folder}，将使用原始音频")
            return original_audio_file

        # 搜索BGM文件
        logger.debug(f"扫描BGM文件夹: {bgm_folder}")
        bgm_files = []
        # 使用通用文件扫描器
        try:
            from utils import scan_files, AUDIO_EXTENSIONS
            bgm_files = scan_files(bgm_folder, AUDIO_EXTENSIONS)
        except ImportError:
            # 回退到原始方法
            bgm_files = glob.glob(os.path.join(bgm_folder, "*.mp3")) + \
                       glob.glob(os.path.join(bgm_folder, "*.wav")) + \
                       glob.glob(os.path.join(bgm_folder, "*.m4a"))
        
        logger.debug(f"找到 {len(bgm_files)} 个BGM文件")

        if not bgm_files:
            logger.warning(f"警告: 在{bgm_folder}中未找到BGM文件，将使用原始音频")
            return original_audio_file

        # 随机选择一个BGM文件
        bgm_file = random.choice(bgm_files)
        logger.info(f"选择BGM文件: {os.path.basename(bgm_file)}")
        logger.debug(f"BGM文件路径: {bgm_file}")

        # 使用安全的资源管理器加载和处理音频
        import time
        start_time = time.time()
        
        try:
            from media_manager import managed_audio_clip
            logger.debug("开始加载音频文件")
            
            with managed_audio_clip(original_audio_file) as original_audio, \
                 managed_audio_clip(bgm_file) as bgm_audio:
                
                # 获取音频时长
                original_duration = original_audio.duration
                bgm_duration = bgm_audio.duration

                logger.info(f"BGM时长: {bgm_duration:.2f}秒, 原始音频时长: {original_duration:.2f}秒")

                # 设置音量比例 (MoviePy 2.x方式)
                original_volume = config.get("original_volume", 1.0)
                bgm_volume = config.get("bgm_volume", 0.3)  # 降低默认值，避免BGM太大声
                logger.debug(f"音量设置 - 原始音频: {original_volume}, BGM: {bgm_volume}")

                # 处理BGM和原始音频
                processed_bgm = bgm_audio
                processed_original = original_audio
                
                # 使用内置AudioLoop功能循环BGM
                if config.get("bgm_loop", True) and bgm_duration < original_duration:
                    # 使用afx.AudioLoop直接循环
                    loops_needed = int(original_duration / bgm_duration) + 1
                    processed_bgm = bgm_audio.with_effects([AudioLoop(duration=original_duration, n_loops=loops_needed)])
                    logger.info(f"已使用afx.AudioLoop循环BGM，循环后时长: {processed_bgm.duration:.2f}秒")
                else:
                    # 仅裁剪BGM
                    processed_bgm = bgm_audio.subclipped(0, min(bgm_duration, original_duration))

                # 调整BGM音量
                if bgm_volume != 1.0:
                    processed_bgm = processed_bgm.with_effects([afx.MultiplyVolume(bgm_volume)])
                    logger.info(f"已调整BGM音量: {bgm_volume}")

                # 调整原始音频音量
                if original_volume != 1.0:
                    processed_original = original_audio.with_effects([afx.MultiplyVolume(original_volume)])
                    logger.info(f"已调整原始音频音量: {original_volume}")

                # 混合音频
                mixed_audio = CompositeAudioClip([processed_original, processed_bgm])
                mixed_audio = mixed_audio.with_duration(original_duration)

                try:
                    # 写入输出文件
                    mixed_audio.write_audiofile(
                        output_audio_file,
                        codec="libmp3lame",
                        bitrate="192k",
                        logger="bar"
                    )

                    elapsed_time = time.time() - start_time
                    logger.info(f"成功混合音频与BGM: {output_audio_file} (耗时: {elapsed_time:.2f}秒)")
                    return output_audio_file
                
                finally:
                    # 确保混合音频被清理
                    if mixed_audio:
                        try:
                            mixed_audio.close()
                        except:
                            pass
        
        except ImportError:
            # 回退到原始方法（保持兼容性）
            original_audio = None
            bgm_audio = None
            mixed_audio = None
            try:
                # 加载原始音频和BGM
                original_audio = AudioFileClip(original_audio_file)
                bgm_audio = AudioFileClip(bgm_file)

                # 获取音频时长
                original_duration = original_audio.duration
                bgm_duration = bgm_audio.duration

                logger.info(f"BGM时长: {bgm_duration:.2f}秒, 原始音频时长: {original_duration:.2f}秒")

                # 设置音量比例 (MoviePy 2.x方式)
                original_volume = config.get("original_volume", 1.0)
                bgm_volume = config.get("bgm_volume", 0.3)  # 降低默认值，避免BGM太大声
                logger.debug(f"音量设置 - 原始音频: {original_volume}, BGM: {bgm_volume}")

                # 使用内置AudioLoop功能循环BGM
                if config.get("bgm_loop", True) and bgm_duration < original_duration:
                    # 使用afx.AudioLoop直接循环
                    loops_needed = int(original_duration / bgm_duration) + 1
                    bgm_audio = bgm_audio.with_effects([AudioLoop(duration=original_duration, n_loops=loops_needed)])
                    logger.info(f"已使用afx.AudioLoop循环BGM，循环后时长: {bgm_audio.duration:.2f}秒")
                else:
                    # 仅裁剪BGM
                    bgm_audio = bgm_audio.subclipped(0, min(bgm_duration, original_duration))

                # 调整BGM音量
                if bgm_volume != 1.0:
                    bgm_audio = bgm_audio.with_effects([afx.MultiplyVolume(bgm_volume)])
                    logger.info(f"已调整BGM音量: {bgm_volume}")

                # 调整原始音频音量
                if original_volume != 1.0:
                    original_audio = original_audio.with_effects([afx.MultiplyVolume(original_volume)])
                    logger.info(f"已调整原始音频音量: {original_volume}")

                # 混合音频
                mixed_audio = CompositeAudioClip([original_audio, bgm_audio])
                mixed_audio = mixed_audio.with_duration(original_duration)

                # 写入输出文件
                mixed_audio.write_audiofile(
                    output_audio_file,
                    codec="libmp3lame",
                    bitrate="192k",
                    logger="bar"
                )

                logger.info(f"成功混合音频与BGM: {output_audio_file}")
                return output_audio_file
            
            finally:
                # 确保所有资源被清理
                for clip in [original_audio, bgm_audio, mixed_audio]:
                    if clip:
                        try:
                            clip.close()
                        except:
                            pass

    except Exception as e:
        logger.error(f"混合音频与BGM时出错: {e}")
        logger.debug(f"错误详情: {traceback.format_exc()}")
        logger.warning("将回退使用原始音频")
        return original_audio_file

