// ExecuTorch speed test on the phone: loads the .so files next to the model (official Android package or your own build), run from the command line via app_process, no app to install.
// Usage (on the phone):
//   CLASSPATH=phone_check.jar LD_LIBRARY_PATH=. app_process . EtBench <model.pte> <threads> <shape e.g. 1,4,2048,256> [runs] [warmup] [window_seconds]
// Prints one line of JSON. crc covers the whole output of the first run; equal values from two runtimes mean byte-identical output.

import com.facebook.soloader.nativeloader.NativeLoader;
import com.facebook.soloader.nativeloader.NativeLoaderDelegate;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Locale;
import java.util.zip.CRC32;
import org.pytorch.executorch.EValue;
import org.pytorch.executorch.Module;
import org.pytorch.executorch.Tensor;

public class EtBench {
  static double statusMb(String key) throws Exception {
    try (BufferedReader r = new BufferedReader(new FileReader("/proc/self/status"))) {
      String line;
      while ((line = r.readLine()) != null) {
        if (line.startsWith(key)) {
          return Long.parseLong(line.substring(key.length() + 1).trim().split("\\s+")[0]) / 1024.0;
        }
      }
    }
    return -1;
  }

  public static void main(String[] a) throws Exception {
    String model = a[0];
    int threads = Integer.parseInt(a[1]);
    String[] dims = a[2].split(",");
    int runs = a.length > 3 ? Integer.parseInt(a[3]) : 20;
    int warmup = a.length > 4 ? Integer.parseInt(a[4]) : 3;
    double windowS = a.length > 5 ? Double.parseDouble(a[5]) : 5.944;

    final String dir = new File(model).getAbsoluteFile().getParent();
    for (String name : new String[] {"c++_shared", "fbjni", "executorch"}) System.load(dir + "/lib" + name + ".so");   // same load order as the app
    // app_process has no app library dir, so make the loader find the .so by absolute path
    NativeLoader.init(new NativeLoaderDelegate() {
      @Override public boolean loadLibrary(String name, int flags) {
        System.load(dir + "/lib" + name + ".so");
        return true;
      }
      @Override public String getLibraryPath(String name) { return dir + "/lib" + name + ".so"; }
      @Override public int getSoSourcesVersion() { return 0; }
    });

    long[] shape = new long[dims.length];
    int n = 1;
    for (int i = 0; i < dims.length; i++) {
      shape[i] = Long.parseLong(dims[i]);
      n *= (int) shape[i];
    }
    float[] data = new float[n];
    int s = 12345;
    for (int i = 0; i < n; i++) {   // pseudo-random input, the same on every run
      s = s * 1664525 + 1013904223;
      data[i] = ((s >>> 9) % 2001 - 1000) / 1000.0f;
    }

    double base = statusMb("VmRSS:");
    long t0 = System.nanoTime();
    Module module = Module.load(model, Module.LOAD_MODE_MMAP, threads);
    module.loadMethod("forward");
    double loadMs = (System.nanoTime() - t0) / 1e6;
    double loaded = statusMb("VmRSS:");
    double loadPeak = statusMb("VmHWM:");

    Tensor input = Tensor.fromBlob(data, shape);
    double[] times = new double[runs];
    double checksum = 0;
    CRC32 crc = new CRC32();   // whole output of the first run, to compare two runtimes byte for byte
    for (int i = 0; i < warmup + runs; i++) {
      long t = System.nanoTime();
      EValue[] out = module.forward(EValue.from(input));
      double dt = (System.nanoTime() - t) / 1e6;
      if (i >= warmup) times[i - warmup] = dt;
      if (i == 0) {
        for (EValue value : out) {
          float[] y = value.toTensor().getDataAsFloatArray();
          for (int k = 0; k < y.length; k += 997) checksum += y[k];
          ByteBuffer bytes = ByteBuffer.allocate(y.length * 4);
          bytes.asFloatBuffer().put(y);
          crc.update(bytes.array());
        }
      }
    }
    Arrays.sort(times);
    double median = times[times.length / 2];
    double mean = Arrays.stream(times).average().orElse(0);
    System.out.println(String.format(Locale.US,
        "{\"runtime\":\"executorch-android\",\"ep\":\"xnnpack\",\"mem\":\"default\",\"model\":\"%s\",\"threads\":%d,\"load_ms\":%.1f,"
            + "\"median_ms\":%.1f,\"min_ms\":%.1f,\"max_ms\":%.1f,\"mean_ms\":%.1f,\"x_realtime\":%.1f,"
            + "\"rss_base_mb\":%.1f,\"rss_loaded_mb\":%.1f,\"rss_load_peak_mb\":%.1f,\"rss_after_mb\":%.1f,\"rss_peak_mb\":%.1f,\"checksum\":%.4f,\"crc\":\"%08x\"}",
        new File(model).getName(), threads, loadMs, median, times[0], times[times.length - 1], mean, windowS * 1000.0 / median,
        base, loaded, loadPeak, statusMb("VmRSS:"), statusMb("VmHWM:"), checksum, crc.getValue()));
    System.exit(0);
  }
}
