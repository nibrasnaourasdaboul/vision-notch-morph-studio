import base64
import json
import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # حد أقصى 20MB لأي صورة


def encode_png_base64(gray_or_bgr_img):
    """تحويل مصفوفة OpenCV إلى نص Base64 بصيغة PNG للعرض المباشر في المتصفح."""
    success, buffer = cv2.imencode(".png", gray_or_bgr_img)
    if not success:
        raise ValueError("فشل ترميز الصورة الناتجة.")
    return "data:image/png;base64," + base64.b64encode(buffer).decode("utf-8")


def normalize_to_uint8(arr):
    """تطبيع أي مصفوفة أعداد عشرية إلى المدى [0, 255] من نوع uint8."""
    arr = np.asarray(arr, dtype=np.float64)
    min_val, max_val = np.min(arr), np.max(arr)
    if max_val - min_val < 1e-12:
        return np.zeros_like(arr, dtype=np.uint8)
    return np.clip((arr - min_val) / (max_val - min_val) * 255.0, 0, 255).astype(np.uint8)


def decode_uploaded_image(file_storage):
    """قراءة أي صورة مرفوعة من المستخدم وتحويلها إلى التدرج الرمادي."""
    raw_bytes = np.frombuffer(file_storage.read(), dtype=np.uint8)
    img = cv2.imdecode(raw_bytes, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("تعذّرت قراءة الصورة. تأكد من رفع ملف صورة صالح (PNG/JPG/WEBP/BMP).")
    return img


def auto_crop_white_border(gray_img, white_thresh=250):
    """قص الإطار الأبيض الخارجي تلقائياً (مفيد للصور المستخرجة من ملفات Word)."""
    mask = gray_img < white_thresh
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) > 10 and len(cols) > 10:
        r0, r1 = rows[0], rows[-1]
        c0, c1 = cols[0], cols[-1]
        if (r0 > 3 or c0 > 3 or r1 < gray_img.shape[0] - 4 or c1 < gray_img.shape[1] - 4):
            pad_r0 = min(r0 + 3, gray_img.shape[0] - 1)
            pad_r1 = max(r1 - 2, pad_r0 + 1)
            pad_c0 = min(c0 + 3, gray_img.shape[1] - 1)
            pad_c1 = max(c1 - 2, pad_c0 + 1)
            return gray_img[pad_r0:pad_r1, pad_c0:pad_c1].copy()
    return gray_img.copy()


def detect_symmetric_peaks(log_mag, num_pairs=2, dc_radius=24, min_dist=15):
    """كشف تلقائي لأزواج القمم الترددية المتناظرة المسببة للضجيج الدوري (بدون scipy)."""
    h, w = log_mag.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist_dc = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    work = log_mag.astype(np.float32).copy()
    work[dist_dc < dc_radius] = -1.0

    ksize = min_dist if min_dist % 2 == 1 else min_dist + 1
    kernel = np.ones((ksize, ksize), dtype=np.uint8)
    dilated = cv2.dilate(work, kernel)
    is_max = (work == dilated) & (work > 0)

    ys, xs = np.where(is_max)
    vals = work[ys, xs]
    order = np.argsort(vals)[::-1]

    selected = []
    for idx in order:
        y, x = int(ys[idx]), int(xs[idx])
        dy, dx = y - cy, x - cx
        too_close = False
        for (sdy, sdx) in selected:
            d1 = np.hypot(dy - sdy, dx - sdx)
            d2 = np.hypot(dy + sdy, dx + sdx)
            if min(d1, d2) < min_dist:
                too_close = True
                break
        if not too_close:
            selected.append([dy, dx])
            if len(selected) >= num_pairs:
                break
    return selected


def build_notch_reject_filter(shape, notch_offsets, d0=7, filter_type="gaussian"):
    """بناء قناع مرشح إيقاف النطاق (Gaussian ناعم أو Ideal حاد)."""
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    u, v = np.ogrid[:rows, :cols]
    H = np.ones((rows, cols), dtype=np.float64)
    d0 = max(float(d0), 1.0)

    for (dy, dx) in notch_offsets:
        d1 = np.sqrt((u - (crow + dy)) ** 2 + (v - (ccol + dx)) ** 2)
        d2 = np.sqrt((u - (crow - dy)) ** 2 + (v - (ccol - dx)) ** 2)
        if filter_type == "ideal":
            H[(d1 <= d0) | (d2 <= d0)] = 0.0
        else:
            H *= 1.0 - np.exp(-(d1 ** 2) / (2.0 * (d0 ** 2)))
            H *= 1.0 - np.exp(-(d2 ** 2) / (2.0 * (d0 ** 2)))
    return H


def draw_peaks_on_spectrum(spectrum_u8, peaks):
    """رسم دوائر مضيئة حول القمم المكتشفة أو المختارة على صورة الطيف."""
    vis = cv2.cvtColor(spectrum_u8, cv2.COLOR_GRAY2BGR)
    h, w = spectrum_u8.shape
    cy, cx = h // 2, w // 2
    for (dy, dx) in peaks:
        p1 = (int(cx + dx), int(cy + dy))
        p2 = (int(cx - dx), int(cy - dy))
        cv2.circle(vis, p1, 10, (90, 230, 255), 2, cv2.LINE_AA)
        cv2.circle(vis, p2, 10, (90, 230, 255), 2, cv2.LINE_AA)
        cv2.circle(vis, p1, 2, (0, 120, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, p2, 2, (0, 120, 255), -1, cv2.LINE_AA)
    return vis


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/process/morphology", methods=["POST"])
def process_morphology():
    try:
        if "image" not in request.files:
            return jsonify({"error": "يرجى اختيار صورة أولاً."}), 400

        img_raw = decode_uploaded_image(request.files["image"])

        threshold_val = int(request.form.get("threshold", 100))
        threshold_val = max(0, min(255, threshold_val))

        kernel_size = int(request.form.get("kernel_size", 31))
        kernel_size = max(3, min(151, kernel_size))
        if kernel_size % 2 == 0:
            kernel_size += 1

        halo_size = int(request.form.get("halo_size", 25))
        halo_size = max(0, min(101, halo_size))
        if halo_size > 0 and halo_size % 2 == 0:
            halo_size += 1

        kernel_shape_name = request.form.get("kernel_shape", "ellipse").lower()
        auto_crop = request.form.get("auto_crop", "true").lower() == "true"

        img = auto_crop_white_border(img_raw) if auto_crop else img_raw

        # 1. التحويل إلى صورة ثنائية
        _, binary_mask = cv2.threshold(img, threshold_val, 255, cv2.THRESH_BINARY)

        # 2. بناء العنصر البنائي
        shape_flag = cv2.MORPH_ELLIPSE if kernel_shape_name == "ellipse" else cv2.MORPH_RECT
        alt_flag = cv2.MORPH_RECT if kernel_shape_name == "ellipse" else cv2.MORPH_ELLIPSE
        kernel = cv2.getStructuringElement(shape_flag, (kernel_size, kernel_size))
        alt_kernel = cv2.getStructuringElement(alt_flag, (kernel_size, kernel_size))

        # 3. الفتح المورفولوجي (Erosion ثم Dilation)
        opened_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        alt_opened_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, alt_kernel)

        num_labels, _, _, _ = cv2.connectedComponentsWithStats(opened_mask)
        detected_count = max(0, num_labels - 1)

        # 4. حذف الأجرام الكبيرة مع توسيع القناع قليلاً لتغطية الهالة الضوئية
        if halo_size >= 3:
            halo_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_size, halo_size))
            expanded_mask = cv2.dilate(opened_mask, halo_kernel, iterations=1)
        else:
            expanded_mask = opened_mask.copy()

        keep_small_mask = cv2.bitwise_not(expanded_mask)

        # 5. استعادة الشدة الضوئية بضرب القناع بالصورة الأصلية
        only_small_stars = cv2.bitwise_and(img, keep_small_mask)
        only_large_bodies = cv2.bitwise_and(img, opened_mask)

        shape_label = "MORPH_ELLIPSE (دائري)" if kernel_shape_name == "ellipse" else "MORPH_RECT (مربع)"
        alt_label = "MORPH_RECT (مربع)" if kernel_shape_name == "ellipse" else "MORPH_ELLIPSE (دائري)"

        return jsonify({
            "ok": True,
            "meta": {
                "width": int(img.shape[1]),
                "height": int(img.shape[0]),
                "detected_count": int(detected_count),
                "threshold": threshold_val,
                "kernel_size": kernel_size,
                "kernel_shape": shape_label,
                "halo_size": halo_size,
            },
            "original": encode_png_base64(img),
            "final": encode_png_base64(only_small_stars),
            "stages": [
                {
                    "step": "01",
                    "title": "الصورة الأصلية (رمادية)",
                    "desc": "تم تحويل الصورة إلى التدرج الرمادي وتجهيزها للمعالجة.",
                    "image": encode_png_base64(img),
                },
                {
                    "step": "02",
                    "title": f"القناع الثنائي (T = {threshold_val})",
                    "desc": "عزل الأجسام الساطعة (الأجرام الكبيرة والنجوم الصغيرة) باللون الأبيض.",
                    "image": encode_png_base64(binary_mask),
                },
                {
                    "step": "03",
                    "title": f"الفتح المورفولوجي ({kernel_size}×{kernel_size})",
                    "desc": f"تآكل لمسح النجوم الصغيرة ثم تمدد لاستعادة الأجرام الكبيرة باستخدام {shape_label}.",
                    "image": encode_png_base64(opened_mask),
                },
                {
                    "step": "04",
                    "title": "عكس القناع بعد تغطية الهالة",
                    "desc": "توسيع قناع الأجرام الكبيرة لحذف التدرّج الضوئي المحيط بها بالكامل.",
                    "image": encode_png_base64(keep_small_mask),
                },
                {
                    "step": "05",
                    "title": "النتيجة النهائية: حذف الأجرام الكبيرة",
                    "desc": "الإبقاء على النجوم الصغيرة والضجيج المحيط بكامل أبعادها وشدتها الضوئية.",
                    "image": encode_png_base64(only_small_stars),
                    "highlight": True,
                },
                {
                    "step": "06",
                    "title": "استرجاع الشدة الضوئية للأجرام الكبيرة",
                    "desc": "ضرب قناع الفتح بالصورة الأصلية لإظهار الأجرام الستة بحوافها الناعمة.",
                    "image": encode_png_base64(only_large_bodies),
                },
                {
                    "step": "07",
                    "title": f"مقارنة هندسية: {alt_label}",
                    "desc": "توضيح أثر شكل العنصر البنائي على استدارة حدود الأجرام المكتشفة.",
                    "image": encode_png_base64(alt_opened_mask),
                },
            ],
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/process/fft", methods=["POST"])
def process_fft():
    try:
        if "image" not in request.files:
            return jsonify({"error": "يرجى اختيار صورة أولاً."}), 400

        img = decode_uploaded_image(request.files["image"])
        d0 = float(request.form.get("d0", 7))
        d0 = max(1.0, min(60.0, d0))
        num_pairs = int(request.form.get("num_pairs", 2))
        num_pairs = max(1, min(10, num_pairs))
        dc_radius = int(request.form.get("dc_radius", 24))
        dc_radius = max(5, min(120, dc_radius))
        filter_type = request.form.get("filter_type", "gaussian").lower()
        mode = request.form.get("mode", "auto").lower()

        custom_notches_raw = request.form.get("notches", "[]")
        custom_notches = []
        try:
            parsed = json.loads(custom_notches_raw)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        custom_notches.append([int(item[0]), int(item[1])])
        except Exception:
            custom_notches = []

        # 1. الانتقال إلى المجال الترددي
        f = np.fft.fft2(img)
        fshift = np.fft.fftshift(f)

        # 2. طيف المطال اللوغاريتمي
        log_mag = np.log1p(np.abs(fshift))
        spectrum_u8 = normalize_to_uint8(log_mag)

        # تحديد القمم: يدوي إذا اختار المستخدم نقاطاً، أو تلقائي
        if mode == "manual" and len(custom_notches) > 0:
            peaks = custom_notches
        else:
            peaks = detect_symmetric_peaks(log_mag, num_pairs=num_pairs, dc_radius=dc_radius, min_dist=15)

        spectrum_marked = draw_peaks_on_spectrum(spectrum_u8, peaks)

        # 3. بناء مرشح إيقاف النطاق وتطبيقه
        H = build_notch_reject_filter(img.shape, peaks, d0=d0, filter_type=filter_type)
        filtered_fshift = fshift * H
        filtered_log_mag = np.log1p(np.abs(filtered_fshift))
        filtered_spectrum_u8 = normalize_to_uint8(filtered_log_mag)

        # 4. العودة إلى المجال المكاني (Inverse FFT)
        f_ishift = np.fft.ifftshift(filtered_fshift)
        img_back = np.fft.ifft2(f_ishift)
        img_restored = np.clip(np.abs(img_back), 0, 255).astype(np.uint8)

        filter_label = "Gaussian Notch (ناعم)" if filter_type == "gaussian" else "Ideal Notch (حاد)"

        return jsonify({
            "ok": True,
            "meta": {
                "width": int(img.shape[1]),
                "height": int(img.shape[0]),
                "center": [int(img.shape[0] // 2), int(img.shape[1] // 2)],
                "peaks": peaks,
                "d0": d0,
                "filter_type": filter_label,
                "mode": "manual" if (mode == "manual" and len(custom_notches) > 0) else "auto",
            },
            "original": encode_png_base64(img),
            "final": encode_png_base64(img_restored),
            "spectrum_raw": encode_png_base64(spectrum_u8),
            "spectrum_marked": encode_png_base64(spectrum_marked),
            "stages": [
                {
                    "step": "01",
                    "title": "الصورة الأصلية (المتأثرة بالضجيج)",
                    "desc": "الصورة المدخلة في المجال المكاني قبل الفلترة الترددية.",
                    "image": encode_png_base64(img),
                },
                {
                    "step": "02",
                    "title": "طيف المطال اللوغاريتمي (2D FFT)",
                    "desc": "تحديد القمم الترددية المتناظرة حول المركز والمسببة للنمط الدوري.",
                    "image": encode_png_base64(spectrum_marked),
                },
                {
                    "step": "03",
                    "title": f"قناع المرشح: {filter_label}",
                    "desc": f"قيمته 1 في جميع المناطق ويقترب من 0 عند القمم (d0 = {d0}).",
                    "image": encode_png_base64(normalize_to_uint8(H)),
                },
                {
                    "step": "04",
                    "title": "الطيف بعد ضربه بالقناع",
                    "desc": "اختفاء القمم الشاذة مع الحفاظ على باقي المركّبات الترددية للصورة.",
                    "image": encode_png_base64(filtered_spectrum_u8),
                },
                {
                    "step": "05",
                    "title": "النتيجة النهائية (Inverse FFT)",
                    "desc": "استعادة الصورة الصافية في المجال المكاني دون تضييع التفاصيل الحادة.",
                    "image": encode_png_base64(img_restored),
                    "highlight": True,
                },
            ],
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
