package dev.nvs.npucheck;

import android.app.Activity;
import android.os.Bundle;
import android.util.Log;
import android.view.WindowManager;
import android.widget.TextView;
import java.io.*;

/** Load the way the app will: put the library in the app's own directory, make it read-only, then System.load */
public class Main extends Activity {
    static native int run(String dir, String log, String[] args);

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        // an app process with no UI is frozen by the system after a few seconds, so open one
        TextView view = new TextView(this);
        view.setText("NPU check");
        view.setPadding(64, 256, 64, 64);
        setContentView(view);
        String src = getIntent().getStringExtra("src");
        String[] args = getIntent().getStringExtra("args").split(",");
        new Thread(() -> {
            File files = getFilesDir();
            String end;
            try {
                File dir = new File(files, "npu");
                dir.mkdirs();
                for (String n : new String[]{"libnvsrunner.so", "libggml-htp-v81.so"}) copy(new File(src, n), new File(dir, n));
                System.load(new File(dir, "libnvsrunner.so").getPath());
                int code = run(dir.getPath(), new File(files, "log.txt").getPath(), args);
                end = "exit " + code;
            } catch (Throwable e) {
                end = Log.getStackTraceString(e);
            }
            Log.i("npucheck", end);
            finish();
        }).start();
    }

    private static void copy(File from, File to) throws IOException {
        to.delete();
        try (InputStream in = new FileInputStream(from); OutputStream out = new FileOutputStream(to)) {
            byte[] b = new byte[1 << 16];
            for (int n; (n = in.read(b)) > 0; ) out.write(b, 0, n);
        }
        to.setReadOnly();
    }
}
