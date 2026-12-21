// Holds a wake lock as shell so the CPU stays awake with the screen off, like the app playing then. Lasts only while the process lives, changes no settings.
// Usage: CLASSPATH=wake_hold.jar app_process /system/bin WakeHold <seconds>
import android.content.Context;
import android.content.ContextWrapper;
import android.os.Looper;
import android.os.PowerManager;
import java.lang.reflect.Field;

public class WakeHold {
  public static void main(String[] a) throws Exception {
    Looper.prepareMainLooper();
    Class<?> at = Class.forName("android.app.ActivityThread");
    Context system = (Context) at.getMethod("getSystemContext").invoke(at.getMethod("systemMain").invoke(null));
    Context shell = new ContextWrapper(system) {
      @Override public String getPackageName() { return "com.android.shell"; }
      @Override public String getOpPackageName() { return "com.android.shell"; }
      @Override public String getAttributionTag() { return null; }
    };
    PowerManager pm = (PowerManager) system.getSystemService(Context.POWER_SERVICE);
    Field f = PowerManager.class.getDeclaredField("mContext");
    f.setAccessible(true);
    f.set(pm, shell);
    PowerManager.WakeLock lock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "nvs:bench");
    lock.acquire(Long.parseLong(a[0]) * 1000L);
    System.out.println("held " + lock.isHeld());
    System.out.flush();
    Thread.sleep(Long.parseLong(a[0]) * 1000L);
    System.exit(0);
  }
}
