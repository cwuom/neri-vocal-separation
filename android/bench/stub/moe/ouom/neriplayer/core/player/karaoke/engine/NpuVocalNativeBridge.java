package moe.ouom.neriplayer.core.player.karaoke.engine;

import java.nio.FloatBuffer;

/** Same name as NpuVocalNativeBridge in the app, only so that the command line can call the libnvsnpu.so built for the app */
public final class NpuVocalNativeBridge {
  public static native long nativeOpen(String directory, String model, int bins, int frames);
  public static native boolean nativeRun(long handle, FloatBuffer input, FloatBuffer output);
  public static native void nativeClose(long handle);
}
