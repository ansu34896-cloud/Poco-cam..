package com.thambling.pococam

import android.content.Context
import android.content.SharedPreferences
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Xml
import org.xmlpull.v1.XmlPullParser
import java.io.File

/**
 * XML look library. Any number of .xml files can be added; each is stored inside the app and can be
 * switched on/off freely. Understands <tag name="x" value="y"/>, <string name="x">y</string> and <look x="y"/>.
 * Recognised keys (substring match): detail/sharp, clarity/texture, saturation, hdr, blur/bokeh.
 */
object LookImport {
    val KEYS = listOf("lookDetail", "lookClarity", "lookSat", "lookHdr", "lookBlur")

    private fun dir(ctx: Context): File = File(ctx.filesDir, "looks").apply { mkdirs() }

    fun list(ctx: Context): List<File> =
        (dir(ctx).listFiles { f -> f.isFile && f.name.endsWith(".xml", true) } ?: emptyArray())
            .sortedBy { it.name.lowercase() }

    /** Copies the picked file into the library (keeps its name, adds a number if it already exists). */
    fun addFile(ctx: Context, uri: Uri): File? {
        var name = "look.xml"
        ctx.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
            if (it.moveToFirst()) it.getString(0)?.let { n -> name = n }
        }
        name = name.replace(Regex("[^A-Za-z0-9._ -]"), "_")
        if (!name.endsWith(".xml", true)) name += ".xml"
        var out = File(dir(ctx), name)
        var i = 2
        while (out.exists()) { out = File(dir(ctx), name.removeSuffix(".xml").removeSuffix(".XML") + "_" + i + ".xml"); i++ }
        val input = ctx.contentResolver.openInputStream(uri) ?: return null
        input.use { ins -> out.outputStream().use { ins.copyTo(it) } }
        return out
    }

    private fun parse(file: File): Map<String, String> {
        val found = LinkedHashMap<String, String>()
        file.inputStream().use { input ->
            val p = Xml.newPullParser()
            p.setInput(input, null)
            var ev = p.eventType
            while (ev != XmlPullParser.END_DOCUMENT) {
                if (ev == XmlPullParser.START_TAG) {
                    val attrs = LinkedHashMap<String, String>()
                    for (i in 0 until p.attributeCount) attrs[p.getAttributeName(i).lowercase()] = p.getAttributeValue(i)
                    val name = attrs["name"]
                    if (name != null) {
                        val v = attrs["value"] ?: runCatching { p.nextText() }.getOrNull()
                        if (v != null) found[name.lowercase()] = v.trim()
                    } else attrs.forEach { (k, v) -> found[k] = v.trim() }
                }
                ev = p.next()
            }
        }
        return found
    }

    /** Makes this file the active look (replaces the previous one). Returns the list of applied settings. */
    fun applyFile(file: File, prefs: SharedPreferences): List<String> {
        val found = parse(file)
        val ed = prefs.edit()
        KEYS.forEach { ed.remove(it) }
        val applied = mutableListOf<String>()
        for ((k, v) in found) {
            val f = v.toFloatOrNull()
            val on = v.equals("true", true) || v.equals("on", true) || (f != null && f > 0f)
            when {
                k.contains("detail") || k.contains("sharp") -> if (f != null) {
                    ed.putFloat("lookDetail", (if (f > 3f) f / 100f else f).coerceIn(0f, 1.5f)); applied += "Detail"
                }
                k.contains("clarity") || k.contains("texture") -> if (f != null) {
                    ed.putFloat("lookClarity", (if (f > 3f) f / 100f else f).coerceIn(0f, 1.2f)); applied += "Clarity"
                }
                k.contains("saturation") || k == "sat" -> if (f != null) {
                    ed.putFloat("lookSat", (if (f > 3f) f / 100f else f).coerceIn(0.6f, 1.6f)); applied += "Colour"
                }
                k.contains("hdr") -> { ed.putBoolean("lookHdr", on); applied += "HDR" }
                k.contains("blur") || k.contains("bokeh") -> if (f != null) {
                    ed.putFloat("lookBlur", (if (f <= 1f) f * 100f else f).coerceIn(0f, 100f)); applied += "Blur"
                }
            }
        }
        ed.putString("lookActive", file.name)
        ed.apply()
        return applied.distinct()
    }

    fun delete(ctx: Context, file: File, prefs: SharedPreferences) {
        val wasActive = prefs.getString("lookActive", null) == file.name
        file.delete()
        if (wasActive) reset(prefs)
    }

    fun reset(prefs: SharedPreferences) {
        val ed = prefs.edit()
        KEYS.forEach { ed.remove(it) }
        ed.remove("lookActive")
        ed.apply()
    }
}
