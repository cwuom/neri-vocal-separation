// Checks a runtime on the phone before packaging: the same .so files and Java interface the app uses, output compared point by point with a reference from the computer.
// Usage (on the phone; the reference files <prefix>.in.f32 / <prefix>.out.f32 come from npu/export_gguf.py --ref):
//   CLASSPATH=phone_check.jar app_process . PhoneCheck et  <lib dir/model.pte> <threads> <runs> <prefix>...
//   CLASSPATH=phone_check.jar app_process . PhoneCheck npu <lib dir> <model.gguf> <runs> <prefix>...

import com.facebook.soloader.nativeloader.NativeLoader;
import com.facebook.soloader.nativeloader.NativeLoaderDelegate;
import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Locale;
import java.util.zip.CRC32;
import moe.ouom.neriplayer.core.player.karaoke.engine.NpuVocalNativeBridge;
import org.pytorch.executorch.EValue;
import org.pytorch.executorch.Module;
import org.pytorch.executorch.Tensor;

public class PhoneCheck {
  static final int BINS = 1024, FRAMES = 768, FLOATS = 4 * BINS * FRAMES;

  interface Net { void run(FloatBuffer input, float[] output) throws Exception; }

  public static void main(String[] a) throws Exception {
    boolean npu = a[0].equals("npu");
    Net net = npu ? npu(new File(a[1]).getAbsoluteFile(), new File(a[2]).getAbsolutePath())
        : executorch(new File(a[1]).getAbsoluteFile(), Integer.parseInt(a[2]));
    int runs = Integer.parseInt(a[3]);
    for (int i = 4; i < a.length; i++) {
      FloatBuffer input = ByteBuffer.allocateDirect(FLOATS * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
      input.put(read(a[i] + ".in.f32")).rewind();
      float[] reference = new float[FLOATS], output = new float[FLOATS];
      read(a[i] + ".out.f32").get(reference);
      double[] ms = new double[runs];
      for (int k = 0; k < runs; k++) {
        long t = System.nanoTime();
        net.run(input, output);
        ms[k] = (System.nanoTime() - t) / 1e6;
      }
      double error = 0, signal = 0;
      for (int k = 0; k < FLOATS; k++) {
        double d = output[k] - reference[k];
        error += d * d;
        signal += (double) reference[k] * reference[k];
      }
      ByteBuffer bytes = ByteBuffer.allocate(FLOATS * 4);
      bytes.asFloatBuffer().put(output);
      CRC32 crc = new CRC32();
      crc.update(bytes.array());
      Arrays.sort(ms);
      System.out.println(String.format(Locale.US, "%s %s: %.1f dB, %.0f ms (min %.0f), crc %08x",
          a[0], new File(a[i]).getName(), 10 * Math.log10(signal / error), ms[runs / 2], ms[0], crc.getValue()));
    }
    System.exit(0);
  }

  static Net npu(File directory, String model) {
    System.load(directory + "/libnvsnpu.so");
    long handle = NpuVocalNativeBridge.nativeOpen(directory.getPath(), model, BINS, FRAMES);
    if (handle == 0) throw new IllegalStateException("npu open failed, see logcat NERI-Karaoke-NPU");
    FloatBuffer out = ByteBuffer.allocateDirect(FLOATS * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
    return (input, output) -> {
      if (!NpuVocalNativeBridge.nativeRun(handle, input, out)) throw new IllegalStateException("npu run failed");
      out.rewind();
      out.get(output);
    };
  }

  static Net executorch(File model, int threads) {
    final String directory = model.getParent();
    for (String name : new String[] {"c++_shared", "fbjni", "executorch"}) System.load(directory + "/lib" + name + ".so");   // same load order as the app
    NativeLoader.init(new NativeLoaderDelegate() {
      @Override public boolean loadLibrary(String name, int flags) { System.load(getLibraryPath("lib" + name + ".so")); return true; }
      @Override public String getLibraryPath(String name) { return directory + "/" + name; }
      @Override public int getSoSourcesVersion() { return 0; }
    });
    Module module = Module.load(model.getPath(), Module.LOAD_MODE_MMAP, threads);
    module.loadMethod("forward");
    return (input, output) -> {
      Tensor x = Tensor.fromBlob(input, new long[] {1, 4, BINS, FRAMES});
      float[] y = module.forward(EValue.from(x))[0].toTensor().getDataAsFloatArray();
      System.arraycopy(y, 0, output, 0, FLOATS);
    };
  }

  static FloatBuffer read(String path) throws Exception {
    return ByteBuffer.wrap(Files.readAllBytes(new File(path).toPath())).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
  }
}
