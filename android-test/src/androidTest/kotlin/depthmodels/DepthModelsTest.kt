package depthmodels

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import kotlin.math.sqrt
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.Parameterized

/**
 * Runs each model of `dist/` on the graphics chip and compares its map with the one from the PC. Knows about the
 * models only what `models.json` says, so it also shows that the description is enough to use them.
 */
@RunWith(Parameterized::class)
class DepthModelsTest(private val id: String) {
    private val model = models().single { it.getString("id") == id }
    private val input = model.getJSONObject("input")
    private val output = model.getJSONObject("output")
    private val height = input.getJSONArray("shape").getInt(2)
    private val width = input.getJSONArray("shape").getInt(3)

    @Test
    fun seesOnTheGraphicsChipWhatItSeesOnThePc() {
        val raw = CompiledModel.create(assets, model.getString("file"), CompiledModel.Options(Accelerator.GPU)).use {
            assertTrue("all of it runs on the graphics chip", it.isNonCpuFullyAccelerated())
            val inputs = it.createInputBuffers()
            val outputs = it.createOutputBuffers()
            try {
                inputs[0].writeFloat(colours())
                it.run(inputs, outputs)
                outputs[0].readFloat()
            } finally {
                (inputs + outputs).forEach { buffer -> buffer.close() }
            }
        }
        assertEquals("points", width * height, raw.size)
        assertTrue("every number is finite", raw.all { it.isFinite() })
        val agreement = correlation(nearness(raw), expected())
        Log.i("DepthModels", "$id: correlation with the PC's map $agreement")
        assertTrue("correlation with the PC's map is $agreement", agreement > 0.99)
    }

    /** All red values, then all green ones, then all blue ones. */
    private fun colours(): FloatArray {
        val pixels = pixels(Bitmap.createScaledBitmap(picture(about.getString("photo")), width, height, true))
        val mean = input.getJSONArray("mean")
        val std = input.getJSONArray("std")
        val size = width * height
        return FloatArray(3 * size) { i ->
            val colour = pixels[i % size] shr (16 - 8 * (i / size)) and 255
            ((colour / 255.0 - mean.getDouble(i / size)) / std.getDouble(i / size)).toFloat()
        }
    }

    /** From 0 (far) to 1 (near), without the 2 % at both ends. */
    private fun nearness(raw: FloatArray): FloatArray {
        val whole = if (output.getBoolean("quarters")) interleave(raw) else raw
        val near = when (output.getString("meaning")) {
            "nearness" -> whole
            "distance" -> FloatArray(whole.size) { 1 / maxOf(whole[it], 1e-4f) }
            else -> error("unknown meaning")
        }
        val sorted = near.sortedArray()
        val low = sorted[sorted.size / 50]
        val high = sorted[sorted.size - 1 - sorted.size / 50]
        assertTrue("there is depth in the map", high > low)
        return FloatArray(near.size) { ((near[it] - low) / (high - low)).coerceIn(0f, 1f) }
    }

    /** Quarter q holds the points with y % 2 == q / 2 and x % 2 == q % 2. */
    private fun interleave(quarters: FloatArray) = FloatArray(quarters.size) { i ->
        val x = i % width
        val y = i / width
        quarters[((y % 2) * 2 + x % 2) * (quarters.size / 4) + (y / 2) * (width / 2) + x / 2]
    }

    private fun expected(): FloatArray {
        val map = picture(model.getString("expectedMap"))
        assertEquals("size of the expected map", width to height, map.width to map.height)
        return pixels(map).let { pixels -> FloatArray(pixels.size) { Color.red(pixels[it]) / 255f } }
    }

    private fun correlation(a: FloatArray, b: FloatArray): Double {
        val meanA = a.average()
        val meanB = b.average()
        var both = 0.0
        var onlyA = 0.0
        var onlyB = 0.0
        for (i in a.indices) {
            both += (a[i] - meanA) * (b[i] - meanB)
            onlyA += (a[i] - meanA) * (a[i] - meanA)
            onlyB += (b[i] - meanB) * (b[i] - meanB)
        }
        return both / sqrt(onlyA * onlyB)
    }

    companion object {
        private val assets = InstrumentationRegistry.getInstrumentation().context.assets
        private val about = JSONObject(assets.open("models.json").use { it.readBytes().decodeToString() })

        private fun models(): List<JSONObject> {
            val all: JSONArray = about.getJSONArray("models")
            return List(all.length()) { all.getJSONObject(it) }
        }

        @JvmStatic
        @Parameterized.Parameters(name = "{0}")
        fun ids() = models().map { it.getString("id") }

        private fun picture(name: String): Bitmap = assets.open(name).use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inScaled = false })!!
        }

        private fun pixels(picture: Bitmap) = IntArray(picture.width * picture.height).also {
            picture.getPixels(it, 0, picture.width, 0, 0, picture.width, picture.height)
        }
    }
}
