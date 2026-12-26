// Only a test: it runs the files in ../dist on Android's graphics chip. There is no app and no library code.
plugins {
    id("com.android.library") version "9.3.0"
    // Not applied: AGP 9 compiles Kotlin itself. Naming it here raises AGP's compiler to the version LiteRT needs.
    id("org.jetbrains.kotlin.android") version "2.4.10" apply false
}

android {
    namespace = "depthmodels"
    compileSdk {
        version = release(37) {
            minorApiLevel = 1
        }
    }
    defaultConfig {
        minSdk = 31
        ndk {
            // x86_64 is for the emulator.
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    androidResources {
        // The models are mapped into memory straight from the APK, which only works uncompressed.
        noCompress += "tflite"
    }
    sourceSets {
        named("androidTest") { assets.directories.add("../dist") }
    }
}

val checkDist by tasks.registering {
    val description = layout.projectDirectory.file("../dist/models.json").asFile
    doLast {
        if (!description.exists()) throw GradleException("There is no dist folder yet. Build the models first: bash build.sh")
    }
}
tasks.named("preBuild") { dependsOn(checkDist) }

dependencies {
    androidTestImplementation("com.google.ai.edge.litert:litert:2.5.0")
    // Without this the models silently run on the processor only.
    androidTestImplementation("com.google.ai.edge.litert:litert-gpu:2.5.0")
    androidTestImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test:runner:1.7.0")
}
