package com.thambling.pococam

import android.graphics.Bitmap
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.Segmentation
import com.google.mlkit.vision.segmentation.selfie.SelfieSegmenterOptions
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import java.util.concurrent.TimeUnit
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** Person segmentation + guided-filter edge refinement (hair strands) + background blur. */
object Portrait {

    private val segmenter by lazy {
        Segmentation.getClient(
            SelfieSegmenterOptions.Builder()
                .setDetectorMode(SelfieSegmenterOptions.SINGLE_IMAGE_MODE)
                .enableRawSizeMask()
                .build()
        )
    }

    /** Foreground "subject" model: finds people AND objects (bottle, pet, product...). Needs Play Services model. */
    private val subjectSegmenter by lazy {
        SubjectSegmentation.getClient(
            SubjectSegmenterOptions.Builder().enableForegroundConfidenceMask().build()
        )
    }

    private fun subjectMask(small: Bitmap): FloatArray? {
        return try {
            val res = Tasks.await(subjectSegmenter.process(InputImage.fromBitmap(small, 0)), 25, TimeUnit.SECONDS)
            val fb = res.foregroundConfidenceMask ?: return null
            val n = small.width * small.height
            fb.rewind()
            if (fb.remaining() < n) return null
            val a = FloatArray(n)
            fb.get(a, 0, n)
            a
        } catch (e: Throwable) { null }
    }

    /** Bilinear resample of a float map. */
    private fun resample(src: FloatArray, sw: Int, sh: Int, dw: Int, dh: Int): FloatArray {
        if (sw == dw && sh == dh) return src
        val out = FloatArray(dw * dh)
        for (y in 0 until dh) {
            val fy = if (dh > 1) y * (sh - 1f) / (dh - 1f) else 0f
            val y0 = fy.toInt()
            val y1 = min(sh - 1, y0 + 1)
            val wy = fy - y0
            for (x in 0 until dw) {
                val fx = if (dw > 1) x * (sw - 1f) / (dw - 1f) else 0f
                val x0 = fx.toInt()
                val x1 = min(sw - 1, x0 + 1)
                val wx = fx - x0
                val top = src[y0 * sw + x0] * (1f - wx) + src[y0 * sw + x1] * wx
                val bot = src[y1 * sw + x0] * (1f - wx) + src[y1 * sw + x1] * wx
                out[y * dw + x] = top * (1f - wy) + bot * wy
            }
        }
        return out
    }

    private fun sm(v: Float): Float {
        val x = if (v < 0f) 0f else if (v > 1f) 1f else v
        return x * x * (3f - 2f * x)
    }

    /**
     * Natural portrait: refined person mask (hair-aware) + depth-like falloff.
     * Background right next to the subject stays almost sharp and gets blurrier with distance,
     * the blur never mixes in subject colours (no halo) and bright lights become soft bokeh.
     * blur: 0..1. Returns null when no person is found.
     */
    fun apply(src: Bitmap, blur: Float): Bitmap? {
        val w = src.width
        val h = src.height

        // 1) segmentation on a ~1280px copy; all mask maths then runs at ~1024px (was 256px) = finer hair edges
        val sc = 1280f / max(w, h)
        val sw = max(1, (w * sc).roundToInt())
        val sh = max(1, (h * sc).roundToInt())
        val small = Bitmap.createScaledBitmap(src, sw, sh, true)
        val wk = 1024f / max(sw, sh)
        val mw = max(1, (sw * wk).roundToInt())
        val mh = max(1, (sh * wk).roundToInt())
        val n = mw * mh
        val work = if (mw == sw && mh == sh) small else Bitmap.createScaledBitmap(small, mw, mh, true)

        // person mask (selfie model, raw model-size mask -> resampled up)
        var personRaw: FloatArray? = null
        try {
            val mask = Tasks.await(segmenter.process(InputImage.fromBitmap(small, 0)), 25, TimeUnit.SECONDS)
            val raw = FloatArray(mask.width * mask.height)
            val buf = mask.buffer
            buf.rewind()
            buf.asFloatBuffer().get(raw)
            personRaw = resample(raw, mask.width, mask.height, mw, mh)
        } catch (e: Throwable) { }
        val person = personRaw
        // subject mask (people + any object), already at ~1280px
        val subjRaw = subjectMask(small)
        val subj = if (subjRaw != null) resample(subjRaw, sw, sh, mw, mh) else null

        var personCover = 0
        if (person != null) for (v in person) if (v > 0.5f) personCover++
        var subjCover = 0
        if (subj != null) for (v in subj) if (v > 0.5f) subjCover++
        val subjOk = subj != null && subjCover > n * 0.01f && subjCover < n * 0.92f

        val m: FloatArray = when {
            person != null && personCover > n * 0.01f -> {
                if (subjOk && subj != null) {
                    // person stays the base; subject model only ADDS pixels close to the person
                    // (hair tips, hands, held objects) so nothing is cut off
                    var near = person.copyOf()
                    repeat(3) { near = box(near, mw, mh, max(6, mw / 18)) }
                    FloatArray(n) { max(person[it], subj[it] * min(1f, near[it] * 4f)) }
                } else person
            }
            subjOk && subj != null -> subj      // no person: product / pet / any object
            else -> return null
        }

        // 2) guided filters at working res: snap the mask to real edges; fine pass keeps thin hair strands
        val gp = IntArray(n)
        work.getPixels(gp, 0, mw, 0, 0, mw, mh)
        val guide = FloatArray(n) {
            val c = gp[it]
            (0.299f * ((c shr 16) and 255) + 0.587f * ((c shr 8) and 255) + 0.114f * (c and 255)) / 255f
        }
        val r = max(6, mw / 100)
        val coarse = guidedFilter(guide, m, mw, mh, r, 0.0006f)
        val fine = guidedFilter(guide, m, mw, mh, max(2, r / 4), 0.0002f)

        // 3) soft alpha. Wide ramp biased to the subject so thin parts (hair tips, hands, straps) are not cut off.
        val alpha = FloatArray(n) { sm((0.6f * coarse[it] + 0.4f * fine[it] - 0.20f) / 0.48f) }

        // 4) "depth": 0 next to the subject (almost sharp) -> 1 far away (full blur)
        val rc = max(6, mw / 18)
        var close = alpha.copyOf()
        repeat(3) { close = box(close, mw, mh, rc) }
        val t = FloatArray(n) { sm(1f - min(1f, close[it] * 2.2f)) }

        // 5) background blur levels, computed only from background pixels (no halo) with bokeh highlights
        val bgW = FloatArray(n) { 1f - alpha[it] }
        val rad3 = max(3f, (0.005f + 0.026f * blur) * mw)
        val radii = intArrayOf(
            max(1, (rad3 * 0.2f).roundToInt()),
            max(2, (rad3 * 0.5f).roundToInt()),
            rad3.roundToInt()
        )
        val chans = Array(3) { c ->
            val shift = 16 - 8 * c
            FloatArray(n) {
                val v = ((gp[it] shr shift) and 255).toFloat()
                val l = guide[it]
                v * (1f + 1.8f * sm((l - 0.78f) / 0.2f))
            }
        }
        // one packed colour map per blur level (keeps memory low)
        val lvPack = Array(3) { IntArray(n) }
        for (k in 0 until 3) {
            var d = bgW.copyOf()
            repeat(3) { d = box(d, mw, mh, radii[k]) }
            for (c in 0 until 3) {
                var x = FloatArray(n) { chans[c][it] * bgW[it] }
                repeat(3) { x = box(x, mw, mh, radii[k]) }
                val shift = 16 - 8 * c
                val pk = lvPack[k]
                for (i in 0 until n) {
                    val orig = ((gp[i] shr shift) and 255).toFloat()
                    val v = if (d[i] > 0.03f) x[i] / d[i] else orig
                    pk[i] = pk[i] or (v.coerceIn(0f, 255f).roundToInt() shl shift)
                }
            }
        }
        val bgPack = IntArray(n)
        val oMap = FloatArray(n)
        for (i in 0 until n) {
            val s = t[i] * 3f
            oMap[i] = sm(min(1f, s))
            var px = 255 shl 24
            for (c in 0 until 3) {
                val shift = 16 - 8 * c
                val l0 = ((lvPack[0][i] shr shift) and 255).toFloat()
                val l1 = ((lvPack[1][i] shr shift) and 255).toFloat()
                val l2 = ((lvPack[2][i] shr shift) and 255).toFloat()
                val v = when {
                    s < 1f -> l0
                    s < 2f -> l0 + (l1 - l0) * (s - 1f)
                    else -> l1 + (l2 - l1) * min(1f, s - 2f)
                }
                px = px or (v.coerceIn(0f, 255f).roundToInt() shl shift)
            }
            bgPack[i] = px
        }

        // 6) composite at full resolution (bilinear sampling of the small maps)
        val fp = IntArray(w * h)
        src.getPixels(fp, 0, w, 0, 0, w, h)
        val xs = FloatArray(w) { if (w > 1) it * (mw - 1f) / (w - 1f) else 0f }
        val x0s = IntArray(w) { xs[it].toInt() }
        val wxs = FloatArray(w) { xs[it] - x0s[it] }
        for (y in 0 until h) {
            val fy = if (h > 1) y * (mh - 1f) / (h - 1f) else 0f
            val y0 = fy.toInt()
            val y1 = min(mh - 1, y0 + 1)
            val wy = fy - y0
            for (x in 0 until w) {
                val x0 = x0s[x]
                val x1 = min(mw - 1, x0 + 1)
                val wx = wxs[x]
                val i00 = y0 * mw + x0
                val i10 = y0 * mw + x1
                val i01 = y1 * mw + x0
                val i11 = y1 * mw + x1
                val w00 = (1f - wx) * (1f - wy)
                val w10 = wx * (1f - wy)
                val w01 = (1f - wx) * wy
                val w11 = wx * wy
                val a = alpha[i00] * w00 + alpha[i10] * w10 + alpha[i01] * w01 + alpha[i11] * w11
                if (a >= 0.998f) continue
                val o = oMap[i00] * w00 + oMap[i10] * w10 + oMap[i01] * w01 + oMap[i11] * w11
                val c = fp[y * w + x]
                var out = 255 shl 24
                for (ch in 0 until 3) {
                    val sh2 = 16 - 8 * ch
                    val f = ((c shr sh2) and 255).toFloat()
                    val b = ((bgPack[i00] shr sh2) and 255) * w00 + ((bgPack[i10] shr sh2) and 255) * w10 +
                        ((bgPack[i01] shr sh2) and 255) * w01 + ((bgPack[i11] shr sh2) and 255) * w11
                    val bg = f * (1f - o) + b * o
                    val v = f * a + bg * (1f - a)
                    out = out or (v.roundToInt().coerceIn(0, 255) shl sh2)
                }
                fp[y * w + x] = out
            }
        }
        return Bitmap.createBitmap(fp, w, h, Bitmap.Config.ARGB_8888)
    }

    private fun box(src: FloatArray, w: Int, h: Int, r: Int): FloatArray {
        val tmp = FloatArray(w * h)
        val out = FloatArray(w * h)
        for (y in 0 until h) {
            val row = y * w
            var sum = 0f
            for (x in 0..min(r, w - 1)) sum += src[row + x]
            for (x in 0 until w) {
                if (x > 0) {
                    val hi = x + r
                    val lo = x - r - 1
                    if (hi < w) sum += src[row + hi]
                    if (lo >= 0) sum -= src[row + lo]
                }
                tmp[row + x] = sum / (min(w - 1, x + r) - max(0, x - r) + 1)
            }
        }
        for (x in 0 until w) {
            var sum = 0f
            for (y in 0..min(r, h - 1)) sum += tmp[y * w + x]
            for (y in 0 until h) {
                if (y > 0) {
                    val hi = y + r
                    val lo = y - r - 1
                    if (hi < h) sum += tmp[hi * w + x]
                    if (lo >= 0) sum -= tmp[lo * w + x]
                }
                out[y * w + x] = sum / (min(h - 1, y + r) - max(0, y - r) + 1)
            }
        }
        return out
    }

    private fun guidedFilter(I: FloatArray, p: FloatArray, w: Int, h: Int, r: Int, eps: Float): FloatArray {
        val n = w * h
        val meanI = box(I, w, h, r)
        val meanP = box(p, w, h, r)
        val ii = FloatArray(n) { I[it] * I[it] }
        val ip = FloatArray(n) { I[it] * p[it] }
        val corrI = box(ii, w, h, r)
        val corrIp = box(ip, w, h, r)
        val a = FloatArray(n)
        val b = FloatArray(n)
        for (i in 0 until n) {
            val varI = corrI[i] - meanI[i] * meanI[i]
            val cov = corrIp[i] - meanI[i] * meanP[i]
            a[i] = cov / (varI + eps)
            b[i] = meanP[i] - a[i] * meanI[i]
        }
        val ma = box(a, w, h, r)
        val mb = box(b, w, h, r)
        return FloatArray(n) {
            val q = ma[it] * I[it] + mb[it]
            if (q < 0f) 0f else if (q > 1f) 1f else q
        }
    }

    private fun boxBlurRgb(px: IntArray, w: Int, h: Int, r: Int) {
        val tmp = IntArray(px.size)
        // horizontal
        for (y in 0 until h) {
            val row = y * w
            var sr = 0; var sg = 0; var sb = 0
            for (x in 0..min(r, w - 1)) {
                val c = px[row + x]; sr += (c shr 16) and 255; sg += (c shr 8) and 255; sb += c and 255
            }
            for (x in 0 until w) {
                if (x > 0) {
                    val hi = x + r
                    val lo = x - r - 1
                    if (hi < w) { val c = px[row + hi]; sr += (c shr 16) and 255; sg += (c shr 8) and 255; sb += c and 255 }
                    if (lo >= 0) { val c = px[row + lo]; sr -= (c shr 16) and 255; sg -= (c shr 8) and 255; sb -= c and 255 }
                }
                val cnt = min(w - 1, x + r) - max(0, x - r) + 1
                tmp[row + x] = (255 shl 24) or ((sr / cnt) shl 16) or ((sg / cnt) shl 8) or (sb / cnt)
            }
        }
        // vertical
        for (x in 0 until w) {
            var sr = 0; var sg = 0; var sb = 0
            for (y in 0..min(r, h - 1)) {
                val c = tmp[y * w + x]; sr += (c shr 16) and 255; sg += (c shr 8) and 255; sb += c and 255
            }
            for (y in 0 until h) {
                if (y > 0) {
                    val hi = y + r
                    val lo = y - r - 1
                    if (hi < h) { val c = tmp[hi * w + x]; sr += (c shr 16) and 255; sg += (c shr 8) and 255; sb += c and 255 }
                    if (lo >= 0) { val c = tmp[lo * w + x]; sr -= (c shr 16) and 255; sg -= (c shr 8) and 255; sb -= c and 255 }
                }
                val cnt = min(h - 1, y + r) - max(0, y - r) + 1
                px[y * w + x] = (255 shl 24) or ((sr / cnt) shl 16) or ((sg / cnt) shl 8) or (sb / cnt)
            }
        }
    }
}
