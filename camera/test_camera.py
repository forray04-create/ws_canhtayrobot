"""
Kiểm tra camera:
- Lấy ảnh liên tục
- Đọc độ phân giải
- Đo FPS
- Lưu ảnh kiểm tra

Phím tắt:
    s : lưu ảnh kiểm tra
    q / ESC : thoát

Chạy:
    python test_camera.py                        # tự tìm camera Logitech, 1920x1080
    python test_camera.py --width 1280 --height 720 --fps 60
    python test_camera.py --name ""  --cam 0     # bỏ tìm theo tên, dùng index 0
    python test_camera.py --list                 # liệt kê camera
"""

import argparse
import os
import sys
import time
from datetime import datetime

import cv2


def parse_args():
    p = argparse.ArgumentParser(description="Test camera: capture, resolution, FPS, save image")
    p.add_argument("--name", type=str, default="Logitech",
                   help="Tìm camera có tên chứa chuỗi này (rỗng = dùng --cam)")
    p.add_argument("--cam", type=int, default=0,
                   help="Chỉ số camera, dùng khi không tìm thấy theo tên (mặc định 0)")
    p.add_argument("--list", action="store_true", help="Liệt kê camera rồi thoát")
    p.add_argument("--width", type=int, default=1920, help="Độ rộng mong muốn (0 = mặc định)")
    p.add_argument("--height", type=int, default=1080, help="Độ cao mong muốn (0 = mặc định)")
    p.add_argument("--fps", type=int, default=30, help="FPS mong muốn (0 = mặc định)")
    p.add_argument("--out", type=str, default="captures", help="Thư mục lưu ảnh")
    p.add_argument("--auto-save", type=float, default=0,
                   help="Tự động lưu ảnh mỗi N giây (0 = tắt)")
    return p.parse_args()


def list_cameras():
    """Trả về danh sách tên camera theo đúng thứ tự index của DirectShow (Windows)."""
    try:
        from pygrabber.dshow_graph import FilterGraph
        return FilterGraph().get_input_devices()
    except Exception as e:
        print(f"[WARN] Không liệt kê được camera ({e})")
        return []


def find_camera_index(name, fallback):
    if not name:
        return fallback
    devices = list_cameras()
    for i, dev in enumerate(devices):
        if name.lower() in dev.lower():
            print(f"[INFO] Tìm thấy '{dev}' tại index {i}")
            return i
    print(f"[WARN] Không thấy camera chứa tên '{name}' trong {devices}, dùng index {fallback}")
    return fallback


def open_camera(index, width, height, fps):
    # Logitech (BRIO, C920...) cần MJPG để chạy độ phân giải cao ở FPS cao;
    # để mặc định (YUY2, không nén) thì 1080p chỉ được ~5 FPS do giới hạn băng thông USB.
    # Với DirectShow, MJPG chỉ có tác dụng khi truyền tham số NGAY LÚC MỞ camera;
    # gọi cap.set(CAP_PROP_FOURCC) sau khi mở sẽ bị bỏ qua.
    params = [cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")]
    if width > 0:
        params += [cv2.CAP_PROP_FRAME_WIDTH, width]
    if height > 0:
        params += [cv2.CAP_PROP_FRAME_HEIGHT, height]
    if fps > 0:
        params += [cv2.CAP_PROP_FPS, fps]

    # Trên Windows dùng CAP_DSHOW để mở camera nhanh hơn
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend, params)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index, cv2.CAP_ANY, params)  # thử lại với backend mặc định
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được camera index {index}")
    return cap


def save_image(frame, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    name = datetime.now().strftime("test_%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"
    path = os.path.join(out_dir, name)
    if cv2.imwrite(path, frame):
        print(f"[SAVE] Đã lưu ảnh: {path}")
    else:
        print(f"[ERROR] Lưu ảnh thất bại: {path}")
    return path


def main():
    args = parse_args()
    if args.list:
        for i, dev in enumerate(list_cameras()):
            print(f"{i}: {dev}")
        return

    index = find_camera_index(args.name, args.cam)
    cap = open_camera(index, args.width, args.height, args.fps)

    # ---- Đọc độ phân giải ----
    prop_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    prop_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    prop_fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
    print(f"[INFO] Độ phân giải (driver báo): {prop_w}x{prop_h}, FPS khai báo: {prop_fps:.1f}, "
          f"định dạng: {fourcc}")
    if fourcc.strip() != "MJPG":
        print("[WARN] Camera không chạy MJPG, FPS ở độ phân giải cao có thể rất thấp.")

    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError("Không đọc được khung hình đầu tiên")
    h, w = frame.shape[:2]
    ch = frame.shape[2] if frame.ndim == 3 else 1
    print(f"[INFO] Độ phân giải thực tế của frame: {w}x{h}, số kênh: {ch}")

    # Lưu một ảnh kiểm tra ngay khi bắt đầu
    save_image(frame, args.out)

    # ---- Vòng lặp lấy ảnh liên tục + đo FPS ----
    frame_count = 0
    total_frames = 0
    fps = 0.0
    t_start = time.perf_counter()
    t_window = t_start
    t_last_save = t_start
    fail_count = 0

    print("[INFO] Nhấn 's' để lưu ảnh, 'q' hoặc ESC để thoát.")
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            fail_count += 1
            if fail_count > 30:
                print("[ERROR] Mất tín hiệu camera.")
                break
            continue
        fail_count = 0

        frame_count += 1
        total_frames += 1
        now = time.perf_counter()

        # Cập nhật FPS mỗi 1 giây
        elapsed = now - t_window
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            frame_count = 0
            t_window = now

        # Tự động lưu theo chu kỳ
        if args.auto_save > 0 and now - t_last_save >= args.auto_save:
            save_image(frame, args.out)
            t_last_save = now

        # Hiển thị thông tin lên ảnh
        h, w = frame.shape[:2]
        display = frame.copy()
        cv2.putText(display, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(display, f"Res: {w}x{h}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Camera Test", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            save_image(frame, args.out)  # lưu ảnh gốc, không có chữ
        elif key in (ord("q"), 27):
            break

    total_time = time.perf_counter() - t_start
    avg_fps = total_frames / total_time if total_time > 0 else 0
    print(f"[RESULT] Tổng frame: {total_frames}, thời gian: {total_time:.2f}s, "
          f"FPS trung bình: {avg_fps:.2f}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
