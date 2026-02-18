#!/usr/bin/env python3
"""
抖音 / Bilibili 视频下载工具 (个人使用)

依赖: pip install yt-dlp
用法:
    python video_downloader.py <url>                    # 下载单个视频
    python video_downloader.py <url1> <url2> ...        # 批量下载
    python video_downloader.py -f urls.txt              # 从文件读取链接
    python video_downloader.py <url> -o /path/to/dir    # 指定输出目录
    python video_downloader.py <url> --audio-only       # 仅下载音频
    python video_downloader.py <url> --info             # 仅查看信息不下载
"""

import argparse
import glob as glob_mod
import http.cookiejar
import json
import os
import re
import shutil
import sqlite3
import ssl
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
DEFAULT_OUTPUT_DIR = str(Path(__file__).resolve().parent.parent / "video")
FILENAME_TEMPLATE = "%(title).80s_%(id)s.%(ext)s"

_DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
_MOBILE_UA = (
    "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Mobile Safari/537.36"
)

# 浏览器 cookie 回退顺序 (firefox 不用 DPAPI，Windows 上最可靠)
_BROWSER_FALLBACK = ["firefox", "edge", "chrome"]

PLATFORM_CONFIGS = {
    "douyin": {
        "match": ["douyin.com", "iesdouyin.com"],
        "extra_args": [
            "--user-agent", _DESKTOP_UA,
            "--referer", "https://www.douyin.com/",
        ],
    },
    "bilibili": {
        "match": ["bilibili.com", "b23.tv"],
        "extra_args": [
            "--referer", "https://www.bilibili.com",
            "--user-agent", _DESKTOP_UA,
        ],
    },
}


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def detect_platform(url: str) -> str | None:
    for name, cfg in PLATFORM_CONFIGS.items():
        if any(domain in url for domain in cfg["match"]):
            return name
    return None


def _extract_douyin_video_id(url: str) -> str | None:
    """从各种抖音 URL 格式中提取视频 ID。"""
    m = re.search(r"/video/(\d+)", url)
    if m:
        return m.group(1)
    m = re.search(r"modal_id=(\d+)", url)
    if m:
        return m.group(1)
    return None


def _has_curl() -> bool:
    try:
        subprocess.run(["curl", "--version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def _has_curl_cffi() -> bool:
    """检查 curl_cffi 是否可用 (yt-dlp --impersonate 的依赖)。"""
    try:
        import curl_cffi  # noqa: F401
        return True
    except ImportError:
        return False


def _ensure_curl_cffi() -> bool:
    """确保 curl_cffi 已安装，未安装则自动安装。"""
    if _has_curl_cffi():
        return True
    print("    curl_cffi 未安装，正在安装 (用于模拟浏览器 TLS 指纹)...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "curl_cffi"],
            capture_output=True, check=True,
        )
        print("    curl_cffi 安装成功")
        return True
    except subprocess.CalledProcessError:
        print("    curl_cffi 安装失败")
        return False


def _has_playwright() -> bool:
    try:
        from playwright.sync_api import sync_playwright  # noqa: F401
        return True
    except ImportError:
        return False


def _ensure_playwright() -> bool:
    """确保 playwright 已安装 (含浏览器)。"""
    if _has_playwright():
        return True
    print("    playwright 未安装，正在安装 (用于抖音视频抓取)...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "playwright"],
            capture_output=True, check=True,
        )
        print("    安装 Chromium 浏览器内核...")
        subprocess.run(
            [sys.executable, "-m", "playwright", "install", "chromium"],
            capture_output=True, check=True,
        )
        print("    playwright 安装成功")
        return True
    except subprocess.CalledProcessError as e:
        print(f"    playwright 安装失败: {e}")
        return False


def _last_error_line(stderr: str) -> str:
    """从 yt-dlp stderr 中提取最后一条 ERROR 行。"""
    for line in reversed(stderr.splitlines()):
        if "ERROR" in line:
            return line.strip()
    return stderr.strip()[-200:] if stderr.strip() else "未知错误"


def _make_no_proxy_env() -> dict:
    """返回清除了代理变量的 env 副本 (解决 Windows 下 --proxy "" 参数丢失问题)。"""
    env = os.environ.copy()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    return env


# ---------------------------------------------------------------------------
# Firefox Cookie 直读 (绕过 yt-dlp 的浏览器 cookie 机制)
# ---------------------------------------------------------------------------
_DOUYIN_COOKIE_DOMAINS = (".douyin.com", "www.douyin.com", "douyin.com")

# yt-dlp 的 Douyin 提取器检查的关键 cookie
_DOUYIN_REQUIRED_COOKIES = ("ttwid",)
_DOUYIN_USEFUL_COOKIES = (
    "ttwid", "__ac_nonce", "__ac_signature", "s_v_web_id",
    "passport_csrf_token", "msToken", "bd_ticket_guard_client_data",
    "sessionid", "sessionid_ss", "sid_guard", "sid_tt", "uid_tt",
)


def _find_firefox_profiles() -> list[Path]:
    """找到所有 Firefox profile 目录。"""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", "")) / "Mozilla" / "Firefox" / "Profiles"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "Firefox" / "Profiles"
    else:
        base = Path.home() / ".mozilla" / "firefox"

    if not base.exists():
        return []

    profiles = []
    for p in base.iterdir():
        if p.is_dir() and (p / "cookies.sqlite").exists():
            profiles.append(p)
    return profiles


def _read_firefox_douyin_cookies(verbose: bool = True) -> tuple[str | None, dict]:
    """直接从 Firefox cookies.sqlite 读取抖音 cookies，写入 cookies.txt。

    返回 (cookies.txt 路径, cookie_dict)。
    cookie_dict 可直接传给 curl_cffi / requests。
    """
    profiles = _find_firefox_profiles()
    if not profiles:
        if verbose:
            print("    未找到 Firefox profile")
        return None

    all_cookies = {}  # name → (value, expiry)

    for profile in profiles:
        db_path = profile / "cookies.sqlite"
        # 复制数据库避免 Firefox 运行时锁定
        tmp_db = os.path.join(tempfile.gettempdir(), "ff_cookies_copy.sqlite")
        try:
            shutil.copy2(db_path, tmp_db)
        except (PermissionError, OSError) as e:
            if verbose:
                print(f"    复制 {profile.name}/cookies.sqlite 失败: {e}")
            continue

        try:
            conn = sqlite3.connect(tmp_db)
            cursor = conn.cursor()
            # Firefox cookie 表结构: name, value, host, path, expiry, ...
            placeholders = ",".join("?" for _ in _DOUYIN_COOKIE_DOMAINS)
            cursor.execute(
                f"SELECT name, value, host, expiry FROM moz_cookies "
                f"WHERE host IN ({placeholders}) OR host LIKE '%douyin.com'",
                _DOUYIN_COOKIE_DOMAINS,
            )
            for name, value, host, expiry in cursor.fetchall():
                if name not in all_cookies or expiry > all_cookies[name][1]:
                    all_cookies[name] = (value, expiry)
            conn.close()
        except Exception as e:
            if verbose:
                print(f"    读取 {profile.name} 数据库失败: {e}")
        finally:
            try:
                os.remove(tmp_db)
            except OSError:
                pass

    if verbose:
        if all_cookies:
            print(f"    Firefox 中找到 {len(all_cookies)} 个抖音 cookie:")
            for name in sorted(all_cookies):
                val = all_cookies[name][0]
                display = f"{val[:25]}..." if len(val) > 25 else val
                marker = " *" if name in _DOUYIN_REQUIRED_COOKIES else ""
                print(f"      {name} = {display}{marker}")

            missing = [c for c in _DOUYIN_REQUIRED_COOKIES if c not in all_cookies]
            if missing:
                print(f"    缺少关键 cookie: {', '.join(missing)}")
                print("    请在 Firefox 中访问 douyin.com 并浏览一个视频")
        else:
            print("    Firefox 中无抖音 cookie")
            print("    请先用 Firefox 打开 https://www.douyin.com 浏览一下")

    if not all_cookies:
        return None, {}

    # cookie dict (name → value) 供 curl_cffi 使用
    cookie_dict = {name: val for name, (val, _) in all_cookies.items()}

    # 写入 cookies.txt (Netscape 格式) 供 yt-dlp 使用
    cookies_path = os.path.join(tempfile.gettempdir(), "firefox_douyin_cookies.txt")
    far_future = 1893456000
    with open(cookies_path, "w") as f:
        f.write("# Netscape HTTP Cookie File\n")
        for name, (value, expiry) in all_cookies.items():
            exp = expiry if expiry > 0 else far_future
            f.write(f".douyin.com\tTRUE\t/\tFALSE\t{exp}\t{name}\t{value}\n")

    return cookies_path, cookie_dict


# ---------------------------------------------------------------------------
# URL 解析
# ---------------------------------------------------------------------------
def resolve_douyin_url(url: str) -> str:
    """解析抖音短链接 / 搜索链接，返回标准 video URL。"""

    # 搜索页 modal_id → 标准 URL
    vid = _extract_douyin_video_id(url)
    if vid and "/video/" not in url:
        resolved = f"https://www.douyin.com/video/{vid}"
        print(f"  [解析] 从URL参数提取视频ID: {vid}")
        print(f"  [解析] 标准URL: {resolved}")
        return resolved

    # 短链接 v.douyin.com → 跟随重定向
    if "v.douyin.com" not in url:
        return url

    print("  [解析] 正在解析抖音短链接...")

    # 使用无代理 opener (避免系统代理干扰)
    no_proxy_opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
    )
    for method in ("HEAD", "GET"):
        try:
            req = urllib.request.Request(url, method=method if method == "HEAD" else None)
            req.add_header("User-Agent", _MOBILE_UA)
            with no_proxy_opener.open(req, timeout=10) as resp:
                final_url = resp.url
            break
        except Exception:
            if method == "GET":
                print("  [解析] 短链接解析失败，使用原始 URL")
                return url
            continue

    m = re.search(r"/video/(\d+)", final_url)
    if m:
        video_id = m.group(1)
        resolved = f"https://www.douyin.com/video/{video_id}"
        print(f"  [解析] 视频ID: {video_id}")
        print(f"  [解析] 标准URL: {resolved}")
        return resolved

    print("  [解析] 无法提取视频ID，使用重定向URL")
    return final_url


# ---------------------------------------------------------------------------
# yt-dlp
# ---------------------------------------------------------------------------
def check_yt_dlp():
    try:
        subprocess.run(["yt-dlp", "--version"], capture_output=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("yt-dlp 未安装，正在安装...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-U", "yt-dlp"], check=True)
        print("yt-dlp 安装完成。\n")


def build_command(
    url: str,
    output_dir: str,
    audio_only: bool = False,
    info_only: bool = False,
    cookies_file: str | None = None,
    cookies_from_browser: str | None = None,
    no_proxy: bool = False,
) -> list[str]:
    cmd = ["yt-dlp"]

    os.makedirs(output_dir, exist_ok=True)
    cmd += ["-o", os.path.join(output_dir, FILENAME_TEMPLATE)]

    platform = detect_platform(url)

    cmd += [
        "--no-overwrites",
        "--no-playlist",
        "--embed-thumbnail",
        "--write-thumbnail",
        "--progress",
        "--no-check-certificates",
    ]

    if _has_curl() and platform != "bilibili":
        cmd += ["--downloader", "curl",
                "--downloader-args", "curl:-k --retry 5 --retry-delay 2"]

    # 注: 国内平台代理绕过在 _run_ytdlp() 中通过环境变量实现
    # 不再使用 --proxy "" (Windows PowerShell 会吞掉空字符串)

    if audio_only:
        cmd += ["-x", "--audio-format", "mp3", "--audio-quality", "0"]
    elif platform == "bilibili":
        cmd += ["-f", "bestvideo[height<=1080]+bestaudio/best",
                "--merge-output-format", "mp4"]
    else:
        cmd += ["-f",
                "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
                "bestvideo[height<=1080]+bestaudio/"
                "best[height<=1080]/best",
                "--merge-output-format", "mp4"]

    if info_only:
        cmd += ["--skip-download", "--print-json"]
    if cookies_file:
        cmd += ["--cookies", cookies_file]
    if cookies_from_browser:
        cmd += ["--cookies-from-browser", cookies_from_browser]

    if platform and platform in PLATFORM_CONFIGS:
        cmd += PLATFORM_CONFIGS[platform].get("extra_args", [])

    # 抖音: 模拟浏览器 TLS 指纹绕过 argus 反爬
    if platform == "douyin" and _has_curl_cffi():
        cmd += ["--impersonate", "chrome"]

    cmd.append(url)
    return cmd


def _run_ytdlp(
    cmd: list[str], quiet: bool = False, clear_proxy: bool = False,
) -> tuple[bool, str]:
    """运行 yt-dlp，返回 (成功, stderr)。

    clear_proxy: 清除环境代理变量 (国内平台直连，替代 --proxy "")。
    """
    env = _make_no_proxy_env() if clear_proxy else None
    if quiet:
        result = subprocess.run(cmd, capture_output=True, text=True, env=env)
        return result.returncode == 0, result.stderr
    else:
        result = subprocess.run(cmd, env=env)
        return result.returncode == 0, ""


# ---------------------------------------------------------------------------
# curl_cffi 直连 (模拟浏览器 TLS 指纹 + Firefox cookie)
# ---------------------------------------------------------------------------
def _douyin_curl_cffi_download(
    video_id: str, cookie_dict: dict, output_dir: str,
) -> bool:
    """使用 curl_cffi 模拟 Chrome 浏览器直接获取抖音视频。

    优势: TLS 指纹 = 真实 Chrome，配合 Firefox 的 33 个 cookie，
    最接近真实浏览器行为。
    """
    try:
        from curl_cffi import requests as cffi_requests
    except ImportError:
        print("    curl_cffi 不可用")
        return False

    headers = {
        "User-Agent": _DESKTOP_UA,
        "Referer": "https://www.douyin.com/",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }

    # --- 方案 A: 视频页面解析 (RENDER_DATA 中含视频信息) ---
    print("    [curl-A] 获取视频页面...")
    page_url = f"https://www.douyin.com/video/{video_id}"
    try:
        resp = cffi_requests.get(
            page_url,
            headers=headers,
            cookies=cookie_dict,
            impersonate="chrome",
            timeout=15,
            allow_redirects=True,
        )
        print(f"    [curl-A] 状态码: {resp.status_code}, 长度: {len(resp.text)}")

        if resp.status_code == 200 and len(resp.text) > 5000:
            html = resp.text
            video_url, title = _extract_video_from_html(html)
            if video_url:
                print(f"    [curl-A] 找到视频: {title}")
                return _download_with_curl_cffi(
                    video_url, video_id, title, output_dir,
                    cookie_dict, headers,
                )

            # 解析失败 → 诊断: 页面中有哪些数据标记?
            markers = [
                "RENDER_DATA", "_SSR_DATA", "__INIT_PROPS__",
                "__pace_f", "playApi", "play_addr", "url_list",
                "awemeDetail", "aweme_detail", "video_id",
                "douyinvod.com", "playAddr",
            ]
            found = [m for m in markers if m in html]
            print(f"    [curl-A] 页面有数据标记: {found}")

            # 保存 HTML 以供分析
            debug_path = os.path.join(tempfile.gettempdir(), "douyin_debug.html")
            with open(debug_path, "w", encoding="utf-8") as f:
                f.write(html)
            print(f"    [curl-A] 页面已保存: {debug_path}")

            # 尝试增强解析
            video_url, title = _extract_video_enhanced(html, video_id)
            if video_url:
                print(f"    [curl-A+] 增强解析找到视频: {title}")
                return _download_with_curl_cffi(
                    video_url, video_id, title, output_dir,
                    cookie_dict, headers,
                )
        elif "验证" in resp.text or "captcha" in resp.text.lower():
            print("    [curl-A] 触发验证码 (CAPTCHA)")
        else:
            snippet = resp.text[:150].replace("\n", " ")
            print(f"    [curl-A] 异常响应 (前150字: {snippet})")
    except Exception as e:
        print(f"    [curl-A] 失败: {e}")

    # --- 方案 B: 主站 API ---
    print("    [curl-B] 尝试抖音 API...")
    api_url = (
        f"https://www.douyin.com/aweme/v1/web/aweme/detail/"
        f"?aweme_id={video_id}&device_platform=webapp&aid=6383"
    )
    try:
        api_headers = {**headers, "Accept": "application/json"}
        resp = cffi_requests.get(
            api_url,
            headers=api_headers,
            cookies=cookie_dict,
            impersonate="chrome",
            timeout=15,
        )
        print(f"    [curl-B] 状态码: {resp.status_code}")

        if resp.status_code == 200 and resp.text.strip().startswith("{"):
            data = resp.json()
            detail = data.get("aweme_detail")
            if detail:
                title = detail.get("desc", "douyin_video") or "douyin_video"
                video_url, _ = _find_douyin_video({"awemeDetail": detail})
                if video_url:
                    if video_url.startswith("//"):
                        video_url = "https:" + video_url
                    print(f"    [curl-B] 找到视频: {title}")
                    return _download_with_curl_cffi(
                        video_url, video_id, title, output_dir,
                        cookie_dict, headers,
                    )
            print(f"    [curl-B] JSON 无视频 (keys: {list(data.keys())[:5]})")
        else:
            snippet = resp.text[:100].replace("\n", " ")
            print(f"    [curl-B] 非 JSON (前100字: {snippet})")
    except Exception as e:
        print(f"    [curl-B] 失败: {e}")

    return False


def _download_with_curl_cffi(
    video_url: str, video_id: str, title: str, output_dir: str,
    cookie_dict: dict, headers: dict,
) -> bool:
    """使用 curl_cffi 下载视频文件。"""
    try:
        from curl_cffi import requests as cffi_requests
    except ImportError:
        # 回退到 urllib
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return _download_file(video_url, video_id, title, output_dir, opener, headers)

    safe_title = re.sub(r'[<>:"/\\|?*\n\r]', "_", title)[:80].strip()
    filename = f"{safe_title}_{video_id}.mp4"
    filepath = os.path.join(output_dir, filename)
    os.makedirs(output_dir, exist_ok=True)

    try:
        print(f"    下载中: {video_url[:80]}...")
        resp = cffi_requests.get(
            video_url,
            headers=headers,
            cookies=cookie_dict,
            impersonate="chrome",
            timeout=120,
            allow_redirects=True,
        )

        if resp.status_code != 200:
            print(f"    下载失败: HTTP {resp.status_code}")
            return False

        with open(filepath, "wb") as f:
            f.write(resp.content)

        size_mb = len(resp.content) / 1048576
        if size_mb < 0.1:
            print(f"    文件太小 ({size_mb:.2f} MB)，可能不是视频")
            os.remove(filepath)
            return False

        print(f"    保存: {filepath} ({size_mb:.1f} MB)")
        return True
    except Exception as e:
        print(f"    下载失败: {e}")
        if os.path.exists(filepath):
            os.remove(filepath)
        return False


# ---------------------------------------------------------------------------
# Playwright 真实浏览器 (最可靠的抖音下载方案)
# ---------------------------------------------------------------------------
def _douyin_playwright_download(
    video_id: str, cookie_dict: dict, output_dir: str,
) -> bool:
    """使用 Playwright 启动真实浏览器，拦截 API 响应获取视频地址。

    原理: 抖音页面是 React SPA，视频数据通过 JS 动态调用 API 加载。
    Playwright 执行完整 JS → 拦截 aweme/detail API → 提取视频 URL。
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("    playwright 不可用")
        return False

    video_url = None
    title = "douyin_video"
    api_data = {}

    def _on_response(response):
        """拦截视频详情 API 响应。"""
        nonlocal video_url, title, api_data
        try:
            url = response.url
            if "aweme/v1" in url and "detail" in url and response.status == 200:
                ct = response.headers.get("content-type", "")
                if "json" in ct or "application" in ct:
                    data = response.json()
                    api_data = data
                    detail = data.get("aweme_detail", {})
                    if not detail:
                        return
                    title = detail.get("desc", "douyin_video") or "douyin_video"
                    video = detail.get("video", {})
                    # playApi (无水印)
                    play_api = video.get("playApi", "")
                    if play_api:
                        video_url = play_api if play_api.startswith("http") else "https:" + play_api
                        return
                    # play_addr → url_list
                    urls = video.get("play_addr", {}).get("url_list", [])
                    if urls:
                        video_url = urls[0]
                        return
                    # bit_rate (最高画质)
                    for br in sorted(
                        video.get("bit_rate", []),
                        key=lambda x: x.get("bit_rate", 0),
                        reverse=True,
                    ):
                        urls = br.get("play_addr", {}).get("url_list", [])
                        if urls:
                            video_url = urls[0]
                            return
        except Exception:
            pass

    page_url = f"https://www.douyin.com/video/{video_id}"

    print(f"    启动浏览器访问: {page_url}")
    pw = sync_playwright().start()
    browser = None
    try:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=_DESKTOP_UA,
            viewport={"width": 1920, "height": 1080},
            locale="zh-CN",
        )

        # 设置 cookie
        cookies_for_pw = []
        for name, value in cookie_dict.items():
            cookies_for_pw.append({
                "name": name,
                "value": value,
                "domain": ".douyin.com",
                "path": "/",
            })
        if cookies_for_pw:
            context.add_cookies(cookies_for_pw)

        page = context.new_page()
        page.on("response", _on_response)

        # 导航并等待 API 响应
        try:
            page.goto(page_url, wait_until="domcontentloaded", timeout=30000)
        except Exception as e:
            print(f"    页面加载异常 (可忽略): {e}")

        # 等待 API 响应 (最多 15 秒)
        for i in range(30):
            if video_url:
                break
            page.wait_for_timeout(500)

        # 如果 API 没捕获到，尝试从 DOM 获取 video 标签
        if not video_url:
            try:
                video_el = page.query_selector("video source, video")
                if video_el:
                    src = video_el.get_attribute("src")
                    if src and ("douyinvod" in src or ".mp4" in src):
                        video_url = src if src.startswith("http") else "https:" + src
                        print("    从 <video> 标签获取到地址")
            except Exception:
                pass
    except Exception as e:
        print(f"    Playwright 异常: {e}")
        return False
    finally:
        # 确保浏览器和 playwright 进程始终被清理
        try:
            if browser:
                browser.close()
        except Exception:
            pass
        try:
            pw.stop()
        except Exception:
            pass

    if not video_url:
        if api_data:
            print(f"    API 有响应但无视频 (keys: {list(api_data.keys())[:5]})")
        else:
            print("    未捕获到视频 API 响应")
        return False

    print(f"    找到视频: {title}")
    print(f"    URL: {video_url[:80]}...")

    # 下载视频 (优先 curl_cffi，回退 urllib)
    if _has_curl_cffi():
        headers = {
            "User-Agent": _DESKTOP_UA,
            "Referer": "https://www.douyin.com/",
        }
        return _download_with_curl_cffi(
            video_url, video_id, title, output_dir, cookie_dict, headers,
        )
    else:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        headers = {"User-Agent": _DESKTOP_UA, "Referer": "https://www.douyin.com/"}
        return _download_file(video_url, video_id, title, output_dir, opener, headers)


# ---------------------------------------------------------------------------
# 抖音 Cookie 与直连 API
# ---------------------------------------------------------------------------
def _get_fresh_douyin_cookies() -> str | None:
    """获取 ttwid + __ac_nonce，手动写入 Netscape cookies.txt。

    不使用 MozillaCookieJar.save() (会丢掉手动写入的 cookie)，
    全程手动拼接 Netscape 格式。
    """
    cookies_path = os.path.join(tempfile.gettempdir(), "douyin_cookies.txt")
    ttwid = None
    extra_cookies = {}  # name → value
    far_future = 1893456000  # 2030-01-01

    # 无代理 opener
    no_proxy_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    # 1) 从注册接口获取 ttwid
    try:
        payload = json.dumps({
            "region": "cn",
            "aid": 1768,
            "needFid": False,
            "service": "www.douyin.com",
            "migrate_info": {"ticket": "", "source": "node"},
            "cbUrlProtocol": "https",
            "union": True,
        }).encode("utf-8")

        req = urllib.request.Request(
            "https://ttwid.bytedance.com/ttwid/union/register/",
            data=payload, method="POST",
        )
        req.add_header("Content-Type", "application/json")
        req.add_header("User-Agent", _DESKTOP_UA)

        with no_proxy_opener.open(req, timeout=10) as resp:
            resp.read()
            for header in resp.headers.get_all("Set-Cookie") or []:
                if "ttwid=" in header:
                    ttwid = header.split("ttwid=")[1].split(";")[0]
                    break
    except Exception as e:
        print(f"    ttwid 注册接口失败: {e}")

    if not ttwid:
        print("    未获取到 ttwid")
        return None

    print(f"    ttwid: {ttwid[:20]}...({len(ttwid)} chars)")

    # 2) 带 ttwid 访问首页拿额外 cookie (无代理)
    try:
        cj = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPCookieProcessor(cj),
        )

        req = urllib.request.Request("https://www.douyin.com/")
        req.add_header("User-Agent", _DESKTOP_UA)
        req.add_header("Cookie", f"ttwid={ttwid}")
        with opener.open(req, timeout=10) as resp:
            resp.read(1024)

        for c in cj:
            if c.domain and "douyin" in c.domain:
                extra_cookies[c.name] = c.value
    except Exception:
        pass

    # 3) 全部手动写入 Netscape 格式 (不经过 MozillaCookieJar.save)
    with open(cookies_path, "w") as f:
        f.write("# Netscape HTTP Cookie File\n")
        f.write(f".douyin.com\tTRUE\t/\tFALSE\t{far_future}\tttwid\t{ttwid}\n")
        for name, value in extra_cookies.items():
            f.write(f".douyin.com\tTRUE\t/\tFALSE\t{far_future}\t{name}\t{value}\n")

    all_names = ["ttwid"] + list(extra_cookies.keys())
    print(f"    写入 cookies.txt: {', '.join(all_names)}")
    return cookies_path


def _douyin_fallback(video_id: str, output_dir: str) -> bool:
    """yt-dlp 全部失败时，依次尝试多个方案直连下载。"""
    print("\n  [策略3] 直连抖音提取视频...")

    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPCookieProcessor(cj),
    )

    headers = {
        "User-Agent": _DESKTOP_UA,
        "Referer": "https://www.douyin.com/",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }

    # 先获取 ttwid (所有方案都可能需要)
    try:
        payload = json.dumps({
            "region": "cn", "aid": 1768, "needFid": False,
            "service": "www.douyin.com",
            "migrate_info": {"ticket": "", "source": "node"},
            "cbUrlProtocol": "https", "union": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://ttwid.bytedance.com/ttwid/union/register/",
            data=payload, method="POST",
        )
        req.add_header("Content-Type", "application/json")
        req.add_header("User-Agent", _DESKTOP_UA)
        with opener.open(req, timeout=10) as resp:
            resp.read()
        has_ttwid = any(c.name == "ttwid" for c in cj)
        print(f"    ttwid: {'已获取' if has_ttwid else '未获取'}")
    except Exception as e:
        print(f"    ttwid 获取失败: {e}")

    # --- 方案 A: iesdouyin 老 API ---
    print("    [A] 尝试 iesdouyin API...")
    try:
        api_url = (
            f"https://www.iesdouyin.com/web/api/v2/aweme/iteminfo/"
            f"?item_ids={video_id}"
        )
        req = urllib.request.Request(api_url)
        req.add_header("User-Agent", _MOBILE_UA)
        with opener.open(req, timeout=10) as resp:
            body = resp.read().decode("utf-8", errors="ignore")

        if body.strip().startswith("{"):
            data = json.loads(body)
            items = data.get("item_list", [])
            if items:
                item = items[0]
                title = item.get("desc", "douyin_video") or "douyin_video"
                video = item.get("video", {})
                play_addr = video.get("play_addr", {})
                url_list = play_addr.get("url_list", [])
                if url_list:
                    video_url = url_list[0].replace("playwm", "play")
                    print(f"    标题: {title}")
                    if _download_file(video_url, video_id, title, output_dir, opener, headers):
                        return True
                print("    [A] 无视频地址")
            else:
                print("    [A] 无数据")
        else:
            print(f"    [A] 非 JSON 响应 (前100字): {body[:100]}")
    except Exception as e:
        print(f"    [A] 失败: {e}")

    # --- 方案 B: iesdouyin 分享页解析 ---
    print("    [B] 尝试 iesdouyin 分享页...")
    try:
        share_url = f"https://www.iesdouyin.com/share/video/{video_id}/"
        req = urllib.request.Request(share_url)
        req.add_header("User-Agent", _MOBILE_UA)
        with opener.open(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

        video_url, title = _extract_video_from_html(html)
        if video_url:
            print(f"    标题: {title}")
            if _download_file(video_url, video_id, title, output_dir, opener, headers):
                return True
        else:
            # 输出页面片段帮助调试
            snippet = html[:300].replace("\n", " ")
            print(f"    [B] 未找到视频数据 (页面前300字: {snippet})")
    except Exception as e:
        print(f"    [B] 失败: {e}")

    # --- 方案 C: douyin.com 主站 API (带 ttwid) ---
    print("    [C] 尝试 douyin.com API...")
    try:
        api_url = (
            f"https://www.douyin.com/aweme/v1/web/aweme/detail/"
            f"?aweme_id={video_id}&device_platform=webapp&aid=6383"
        )
        req = urllib.request.Request(api_url)
        for k, v in headers.items():
            req.add_header(k, v)
        req.add_header("Accept", "application/json")

        with opener.open(req, timeout=15) as resp:
            body = resp.read().decode("utf-8", errors="ignore")

        if body.strip().startswith("{"):
            data = json.loads(body)
            detail = data.get("aweme_detail")
            if detail:
                title = detail.get("desc", "douyin_video") or "douyin_video"
                video_url, _ = _find_douyin_video({"awemeDetail": detail})
                if video_url:
                    if video_url.startswith("//"):
                        video_url = "https:" + video_url
                    print(f"    标题: {title}")
                    return _download_file(video_url, video_id, title, output_dir, opener, headers)
            print(f"    [C] JSON 中无 aweme_detail (keys: {list(data.keys())[:5]})")
        else:
            print(f"    [C] 非 JSON 响应 (前100字): {body[:100]}")
    except Exception as e:
        print(f"    [C] 失败: {e}")

    # --- 方案 D: douyin.com 页面解析 ---
    print("    [D] 尝试 douyin.com 页面解析...")
    return _douyin_page_fallback(video_id, output_dir, opener, headers)


def _extract_video_from_html(html: str) -> tuple[str | None, str]:
    """从抖音/iesdouyin 页面 HTML 中提取视频 URL。支持多种嵌入格式。"""
    # 尝试多种 JSON 嵌入模式
    patterns = [
        r'<script\s+id="RENDER_DATA"[^>]*>(.*?)</script>',
        r'window\._SSR_DATA\s*=\s*({.*?})\s*</script>',
        r'window\.__INIT_PROPS__\s*=\s*({.*?})\s*</script>',
    ]
    for pat in patterns:
        m = re.search(pat, html, re.DOTALL)
        if m:
            raw = m.group(1)
            try:
                data = json.loads(urllib.parse.unquote(raw))
            except json.JSONDecodeError:
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
            url, title = _find_douyin_video(data)
            if url:
                if url.startswith("//"):
                    url = "https:" + url
                return url, title

    # 最后尝试: 直接从 HTML 中正则匹配视频 URL
    m = re.search(r'"playApi"\s*:\s*"(//[^"]+)"', html)
    if m:
        url = "https:" + m.group(1)
        # 尝试拿标题
        tm = re.search(r'"desc"\s*:\s*"([^"]{1,200})"', html)
        title = tm.group(1) if tm else "douyin_video"
        return url, title

    # 匹配 play_addr url_list 中的地址
    m = re.search(r'"url_list"\s*:\s*\["(https?://[^"]+)"', html)
    if m:
        url = m.group(1)
        tm = re.search(r'"desc"\s*:\s*"([^"]{1,200})"', html)
        title = tm.group(1) if tm else "douyin_video"
        return url, title

    return None, "douyin_video"


def _extract_video_enhanced(html: str, video_id: str) -> tuple[str | None, str]:
    """增强版视频提取: 覆盖抖音 2024-2026 各版本页面格式。"""

    # 1) self.__pace_f.push (Next.js hydration，新版抖音常用)
    #    格式: self.__pace_f.push([0,JSON_STRING])
    pace_chunks = re.findall(
        r'self\.__pace_f\.push\(\[[\d,]*"(.*?)"\]\)', html, re.DOTALL
    )
    for chunk in pace_chunks:
        # 这些 chunk 可能是转义的 JSON 字符串
        try:
            unescaped = chunk.replace('\\"', '"').replace("\\\\", "\\")
            if "playApi" in unescaped or "play_addr" in unescaped or "video" in unescaped:
                # 尝试从中提取 JSON 对象
                for m in re.finditer(r'\{[^{}]*"awemeDetail"[^{}]*\{.*?\}.*?\}', unescaped, re.DOTALL):
                    try:
                        data = json.loads(m.group(0))
                        url, title = _find_douyin_video(data)
                        if url:
                            if url.startswith("//"):
                                url = "https:" + url
                            return url, title
                    except json.JSONDecodeError:
                        pass
        except Exception:
            pass

    # 2) RENDER_DATA 多 key 格式: RENDER_DATA 可能有多个顶层 key
    #    每个 key 的值可能包含 awemeDetail
    m = re.search(r'<script\s+id="RENDER_DATA"[^>]*>(.*?)</script>', html, re.DOTALL)
    if m:
        raw = m.group(1)
        try:
            data = json.loads(urllib.parse.unquote(raw))
        except json.JSONDecodeError:
            data = None

        if isinstance(data, dict):
            # 遍历所有顶层 key，每个可能是一个路由的数据
            for key, value in data.items():
                if isinstance(value, dict):
                    url, title = _find_douyin_video(value)
                    if url:
                        if url.startswith("//"):
                            url = "https:" + url
                        return url, title

    # 3) 搜索所有 <script> 标签中的 JSON
    for m in re.finditer(r'<script[^>]*>(.*?)</script>', html, re.DOTALL):
        script = m.group(1)
        if len(script) < 200 or "playApi" not in script:
            continue
        # 寻找 JSON 对象
        for jm in re.finditer(r'(\{["\x27].*?\})\s*[;\n<]', script, re.DOTALL):
            try:
                data = json.loads(jm.group(1))
                url, title = _find_douyin_video(data)
                if url:
                    if url.startswith("//"):
                        url = "https:" + url
                    return url, title
            except (json.JSONDecodeError, RecursionError):
                pass

    # 4) 直接搜索视频 CDN URL (douyinvod.com / bytevcloudcdn.com)
    cdn_patterns = [
        # 带 URI path 的完整视频 URL
        r'(https?://[a-z0-9-]+\.douyinvod\.com/[^\s"\'<>]+\.mp4[^\s"\'<>]*)',
        r'(https?://[a-z0-9-]+\.bytevcloudcdn\.com/[^\s"\'<>]+)',
        r'(//[a-z0-9-]+\.douyinvod\.com/[^\s"\'<>]+)',
    ]
    for pat in cdn_patterns:
        urls = re.findall(pat, html)
        for url in urls:
            if url.startswith("//"):
                url = "https:" + url
            # 过滤掉图片/封面等非视频 URL
            if any(ext in url for ext in (".jpg", ".jpeg", ".png", ".webp")):
                continue
            # 获取标题
            tm = re.search(r'"desc"\s*:\s*"([^"]{1,200})"', html)
            title = tm.group(1) if tm else "douyin_video"
            return url, title

    # 5) 从 URL-encoded 内容中搜索 (有些数据是双重编码的)
    decoded = urllib.parse.unquote(html)
    if decoded != html:
        # playApi 在 decoded 中
        m = re.search(r'"playApi"\s*:\s*"(//[^"]+)"', decoded)
        if m:
            url = "https:" + m.group(1)
            tm = re.search(r'"desc"\s*:\s*"([^"]{1,200})"', decoded)
            title = tm.group(1) if tm else "douyin_video"
            return url, title

    return None, "douyin_video"


def _douyin_page_fallback(
    video_id: str, output_dir: str, opener, headers: dict,
) -> bool:
    """从抖音视频页面 HTML 中提取视频地址。"""
    page_url = f"https://www.douyin.com/video/{video_id}"
    try:
        req = urllib.request.Request(page_url)
        for k, v in headers.items():
            req.add_header(k, v)
        with opener.open(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

        video_url, title = _extract_video_from_html(html)
        if not video_url:
            print("    [D] 未找到视频数据")
            return False

        print(f"    标题: {title}")
        return _download_file(video_url, video_id, title, output_dir, opener, headers)

    except Exception as e:
        print(f"    [D] 失败: {e}")
        return False


def _download_file(
    video_url: str, video_id: str, title: str, output_dir: str,
    opener, headers: dict,
) -> bool:
    """下载视频文件到本地。"""
    safe_title = re.sub(r'[<>:"/\\|?*\n\r]', "_", title)[:80].strip()
    filename = f"{safe_title}_{video_id}.mp4"
    filepath = os.path.join(output_dir, filename)
    os.makedirs(output_dir, exist_ok=True)

    req = urllib.request.Request(video_url)
    for k, v in headers.items():
        req.add_header(k, v)

    try:
        with opener.open(req, timeout=120) as resp:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total else None

            with open(filepath, "wb") as f:
                downloaded = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes:
                        pct = downloaded * 100 / total_bytes
                        print(
                            f"\r    进度: {pct:.1f}% "
                            f"({downloaded / 1048576:.1f}/{total_bytes / 1048576:.1f} MB)",
                            end="", flush=True,
                        )
                    else:
                        print(
                            f"\r    已下载: {downloaded / 1048576:.1f} MB",
                            end="", flush=True,
                        )

        size_mb = os.path.getsize(filepath) / 1048576
        print(f"\n    保存: {filepath} ({size_mb:.1f} MB)")
        return True
    except Exception as e:
        print(f"\n    下载失败: {e}")
        # 清理不完整文件
        if os.path.exists(filepath):
            os.remove(filepath)
        return False


def _find_douyin_video(data) -> tuple[str | None, str]:
    """递归搜索 JSON 数据，找到视频 URL 和标题。"""
    video_url = None
    title = "douyin_video"

    def _search(obj):
        nonlocal video_url, title
        if isinstance(obj, dict):
            detail = obj.get("awemeDetail") or obj.get("aweme_detail")
            if detail and isinstance(detail, dict):
                title = detail.get("desc", title) or title
                video = detail.get("video", {})
                # playApi (无水印)
                play_api = video.get("playApi") or ""
                if play_api:
                    video_url = play_api if play_api.startswith("http") else "https:" + play_api
                    return True
                # play_addr.url_list
                urls = video.get("play_addr", {}).get("url_list", [])
                if urls:
                    video_url = urls[0]
                    return True
                # bit_rate (最高质量)
                for br in video.get("bit_rate", []):
                    urls = br.get("play_addr", {}).get("url_list", [])
                    if urls:
                        video_url = urls[0]
                        return True
            for v in obj.values():
                if _search(v):
                    return True
        elif isinstance(obj, list):
            for item in obj:
                if _search(item):
                    return True
        return False

    _search(data)
    return video_url, title


# ---------------------------------------------------------------------------
# Bilibili: yt-dlp Python API + 宽松 SSL (解决 Python 3.12+ CDN SSL 问题)
# ---------------------------------------------------------------------------
def _make_permissive_ssl_context():
    """创建宽松的 SSL 上下文，兼容 B站 CDN。

    Python 3.12+ 移除了 OP_LEGACY_SERVER_CONNECT，导致 B站 CDN
    报 UNEXPECTED_EOF_WHILE_READING。通过降低 SECLEVEL 和允许旧协议来修复。
    """
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    # 降低 cipher 安全等级，允许 B站 CDN 使用的旧 cipher suite
    for ciphers in ("DEFAULT@SECLEVEL=1", "DEFAULT"):
        try:
            ctx.set_ciphers(ciphers)
            break
        except ssl.SSLError:
            continue
    # 允许 TLS 1.0+ (部分 CDN 节点可能不支持 1.2+)
    ctx.minimum_version = ssl.TLSVersion.MINIMUM_SUPPORTED
    return ctx


def _bilibili_ytdlp_api_download(
    url: str,
    output_dir: str,
    audio_only: bool = False,
    info_only: bool = False,
    clear_proxy: bool = False,
) -> bool:
    """使用 yt-dlp Python API 下载 B站视频，绕过 SSL 兼容性问题。

    核心原理: monkey-patch ssl.create_default_context，让 yt-dlp 内部的
    urllib HTTPS 连接使用宽松的 SSL 上下文。
    """
    try:
        import yt_dlp
    except ImportError:
        print("    yt-dlp 未安装为 Python 包，跳过此策略")
        return False

    # 保存原始 SSL 上下文工厂
    _orig_create = ssl.create_default_context
    _orig_default_https = getattr(ssl, "_create_default_https_context", None)

    # Monkey-patch: 替换为宽松上下文
    def _patched_create(*args, **kwargs):
        return _make_permissive_ssl_context()

    ssl.create_default_context = _patched_create
    ssl._create_default_https_context = _patched_create

    # 清除代理环境变量 (国内平台直连)
    old_env = {}
    if clear_proxy:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                     "http_proxy", "https_proxy", "all_proxy"):
            if key in os.environ:
                old_env[key] = os.environ.pop(key)
        os.environ["NO_PROXY"] = "*"
        os.environ["no_proxy"] = "*"

    try:
        os.makedirs(output_dir, exist_ok=True)

        ydl_opts = {
            "outtmpl": os.path.join(output_dir, FILENAME_TEMPLATE),
            "nooverwrites": True,
            "noplaylist": True,
            "writethumbnail": True,
            "embedthumbnail": True,
            "nocheckcertificate": True,
            "merge_output_format": "mp4",
            "progress_hooks": [_ytdlp_progress_hook],
            "source_address": "0.0.0.0",  # 强制 IPv4
            "http_headers": {
                "Referer": "https://www.bilibili.com",
                "User-Agent": _DESKTOP_UA,
            },
        }

        if audio_only:
            ydl_opts.update({
                "format": "bestaudio/best",
                "postprocessors": [{
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "0",
                }],
            })
        elif info_only:
            ydl_opts["skip_download"] = True
        else:
            ydl_opts["format"] = "bestvideo[height<=1080]+bestaudio/best"

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            rc = ydl.download([url])
            return rc == 0

    except Exception as e:
        print(f"    yt-dlp API 失败: {e}")
        return False
    finally:
        # 恢复原始 SSL 上下文工厂
        ssl.create_default_context = _orig_create
        if _orig_default_https is not None:
            ssl._create_default_https_context = _orig_default_https
        else:
            ssl._create_default_https_context = ssl.create_default_context

        # 恢复代理环境变量
        for key, val in old_env.items():
            os.environ[key] = val
        if clear_proxy:
            os.environ.pop("NO_PROXY", None)
            os.environ.pop("no_proxy", None)


def _ytdlp_progress_hook(d):
    """yt-dlp 下载进度回调。"""
    if d["status"] == "downloading":
        pct = d.get("_percent_str", "?%")
        speed = d.get("_speed_str", "?")
        eta = d.get("_eta_str", "?")
        print(f"\r    下载中: {pct}  速度: {speed}  剩余: {eta}", end="", flush=True)
    elif d["status"] == "finished":
        print(f"\n    完成: {d.get('filename', '')}")


# ---------------------------------------------------------------------------
# 下载主逻辑 (含智能重试)
# ---------------------------------------------------------------------------
def download(
    url: str,
    output_dir: str,
    audio_only: bool = False,
    info_only: bool = False,
    cookies_file: str | None = None,
    cookies_from_browser: str | None = None,
    no_proxy: bool = False,
) -> bool:
    platform = detect_platform(url) or "未知平台"
    bypass_proxy = platform in ("bilibili", "douyin") and not no_proxy

    print(f"\n{'='*60}")
    print(f"  平台: {platform}")
    print(f"  链接: {url}")
    print(f"  输出: {output_dir}")
    if audio_only:
        print("  模式: 仅音频 (MP3)")
    if info_only:
        print("  模式: 仅查看信息")
    if bypass_proxy:
        print("  代理: 已绕过 (国内平台直连)")

    original_url = url

    # 抖音 URL 标准化
    if platform == "douyin":
        url = resolve_douyin_url(url)

    print(f"{'='*60}\n")

    # ------------------------------------------------------------------
    # 用户明确指定了 cookie → 单次尝试
    # ------------------------------------------------------------------
    if cookies_file or cookies_from_browser:
        cmd = build_command(
            url, output_dir, audio_only, info_only,
            cookies_file, cookies_from_browser, no_proxy,
        )
        ok, _ = _run_ytdlp(cmd, clear_proxy=bypass_proxy)
        if ok:
            print(f"\n[OK] 下载成功: {original_url}")
        else:
            print(f"\n[FAIL] 下载失败: {original_url}")
        return ok

    # ------------------------------------------------------------------
    # 抖音: 自动策略
    # ------------------------------------------------------------------
    if platform == "douyin":
        # 前置: 确保 curl_cffi 可用 (模拟浏览器 TLS 指纹)
        _ensure_curl_cffi()

        video_id = _extract_douyin_video_id(url)
        ff_cookie_dict = {}

        # 策略1: 直读 Firefox cookies.sqlite
        print("  [策略1] 直读 Firefox cookie 数据库...")
        ff_cookies_path, ff_cookie_dict = _read_firefox_douyin_cookies(verbose=True)

        if ff_cookies_path:
            # 1a: yt-dlp + Firefox cookies.txt
            cmd = build_command(
                url, output_dir, audio_only, info_only,
                cookies_file=ff_cookies_path, no_proxy=no_proxy,
            )
            ok, stderr = _run_ytdlp(cmd, quiet=True, clear_proxy=bypass_proxy)
            if ok:
                print(f"\n[OK] 下载成功 (via Firefox 直读): {original_url}")
                return True
            print(f"    yt-dlp 仍失败 - {_last_error_line(stderr)}")

        # 策略2: curl_cffi + Firefox cookie (模拟 Chrome TLS + 真实 cookie)
        #   抖音是 SPA，初始 HTML 中 videoDetail=null，数据靠 JS 加载
        #   curl_cffi 能绕过 TLS 指纹检测，但拿不到 JS 动态加载的数据
        #   保留此策略以防抖音恢复 SSR 渲染
        if ff_cookie_dict and video_id and not audio_only and not info_only:
            print(f"\n  [策略2] curl_cffi 模拟浏览器 + Firefox cookie...")
            if _douyin_curl_cffi_download(video_id, ff_cookie_dict, output_dir):
                print(f"\n[OK] 下载成功 (via curl_cffi): {original_url}")
                return True

        # 策略3: Playwright 真实浏览器 (执行 JS，拦截 API)
        #   这是抖音 SPA 架构下最可靠的方案
        if video_id and not audio_only and not info_only:
            print(f"\n  [策略3] Playwright 真实浏览器...")
            if _ensure_playwright():
                if _douyin_playwright_download(video_id, ff_cookie_dict, output_dir):
                    print(f"\n[OK] 下载成功 (via Playwright): {original_url}")
                    return True

        # 策略4: yt-dlp 内置浏览器 cookie (备用)
        for browser in _BROWSER_FALLBACK:
            print(f"  [策略4] 尝试 yt-dlp {browser} cookies...")
            cmd = build_command(
                url, output_dir, audio_only, info_only,
                cookies_from_browser=browser, no_proxy=no_proxy,
            )
            ok, stderr = _run_ytdlp(cmd, quiet=True, clear_proxy=bypass_proxy)
            if ok:
                print(f"\n[OK] 下载成功 (via {browser}): {original_url}")
                return True
            err = _last_error_line(stderr)
            if "DPAPI" in err or "Could not copy" in err or "not found" in err.lower():
                print(f"    {browser} 不可用 (DPAPI/权限)")
            elif "Fresh cookies" in err:
                print(f"    {browser} cookie 不满足 yt-dlp 要求")
            else:
                print(f"    失败 - {err}")

        print(f"\n[FAIL] 所有策略均失败: {original_url}")
        print()
        print("  提示: 抖音反爬系统较强，建议尝试:")
        print("  1. 更新 yt-dlp: pip install -U yt-dlp")
        print("  2. 在 Firefox 中打开该视频 → 右键 → 检查 → Network")
        print("     找到视频请求 (mp4) 复制 URL，直接用浏览器下载")
        print("  3. 使用浏览器扩展 (如 Video DownloadHelper)")
        return False

    # ------------------------------------------------------------------
    # Bilibili: 多策略重试 (CDN SSL 兼容性问题)
    #
    # 问题根因:
    #   - Windows curl (schannel) 与 B站 CDN TLS 握手失败 (error 35)
    #   - Python 3.12+ 移除了 OP_LEGACY_SERVER_CONNECT，--legacy-server-connect 无效
    #   - Python ssl 模块报 UNEXPECTED_EOF_WHILE_READING
    #
    # 解决方案: 用 yt-dlp Python API + monkey-patch ssl 上下文，降低安全等级
    # ------------------------------------------------------------------
    if platform == "bilibili":
        # 策略1: yt-dlp Python API + 宽松 SSL 上下文
        print("  [策略1] yt-dlp API + 宽松 SSL...")
        if _bilibili_ytdlp_api_download(
            url, output_dir, audio_only, info_only, bypass_proxy,
        ):
            print(f"\n[OK] 下载成功 (via yt-dlp API): {original_url}")
            return True

        # 策略2: curl 强制 TLS 1.2 (备用)
        if _has_curl():
            print("  [策略2] curl + TLS 1.2...")
            cmd = build_command(url, output_dir, audio_only, info_only, no_proxy=no_proxy)
            cmd = cmd[:-1] + [
                "--downloader", "curl",
                "--downloader-args",
                "curl:-k --tlsv1.2 --tls-max 1.2 --retry 3 --retry-delay 2",
                cmd[-1],
            ]
            ok, stderr = _run_ytdlp(cmd, quiet=True, clear_proxy=bypass_proxy)
            if ok:
                print(f"\n[OK] 下载成功 (via curl TLS 1.2): {original_url}")
                return True
            print(f"    失败 - {_last_error_line(stderr)}")

        print(f"\n[FAIL] 下载失败: {original_url}")
        return False

    # ------------------------------------------------------------------
    # 其他平台: 单次 yt-dlp
    # ------------------------------------------------------------------
    cmd = build_command(url, output_dir, audio_only, info_only, no_proxy=no_proxy)
    ok, _ = _run_ytdlp(cmd, clear_proxy=bypass_proxy)
    if ok:
        print(f"\n[OK] 下载成功: {original_url}")
    else:
        print(f"\n[FAIL] 下载失败: {original_url}")
    return ok


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="抖音/Bilibili 视频下载工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s https://v.douyin.com/xxxxx
  %(prog)s https://www.bilibili.com/video/BV1xx411c7XY
  %(prog)s -f urls.txt -o ~/my_videos
  %(prog)s https://www.bilibili.com/video/BV1xx --audio-only
        """,
    )
    parser.add_argument("urls", nargs="*", help="视频链接 (支持多个)")
    parser.add_argument("-f", "--file", help="从文件读取链接 (每行一个)")
    parser.add_argument(
        "-o", "--output", default=DEFAULT_OUTPUT_DIR,
        help=f"输出目录 (默认: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--audio-only", action="store_true", help="仅下载音频 (MP3)")
    parser.add_argument("--info", action="store_true", help="仅查看视频信息，不下载")
    parser.add_argument("--cookies", help="cookies.txt 文件路径")
    parser.add_argument(
        "--cookies-from-browser", metavar="BROWSER",
        help="从浏览器读取 cookies (chrome/firefox/edge)",
    )
    parser.add_argument(
        "--use-proxy", action="store_true",
        help="B站也通过代理下载 (默认B站直连绕过代理)",
    )

    args = parser.parse_args()

    urls = list(args.urls)
    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"错误: 文件不存在: {args.file}")
            sys.exit(1)
        with open(file_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    urls.append(line)

    if not urls:
        parser.print_help()
        sys.exit(0)

    check_yt_dlp()

    success, failed = 0, 0
    for url in urls:
        ok = download(
            url,
            output_dir=args.output,
            audio_only=args.audio_only,
            info_only=args.info,
            cookies_file=args.cookies,
            cookies_from_browser=args.cookies_from_browser,
            no_proxy=args.use_proxy,
        )
        if ok:
            success += 1
        else:
            failed += 1

    print(f"\n{'='*60}")
    print(f"  完成: {success} 成功, {failed} 失败, 共 {len(urls)} 个")
    print(f"  文件保存在: {args.output}")
    print(f"{'='*60}")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
