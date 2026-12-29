// The installer. build.ps1 adds the app as a zip behind this program: [program][zip][zip length, 8 bytes]["UMISETUP"].
// It needs no administrator rights and downloads nothing.  Options: /silent  /noshortcuts  /dir "folder"
using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

[assembly: AssemblyTitle("UMI Checker Setup")]
[assembly: AssemblyProduct("UMI Checker")]
[assembly: AssemblyVersion("1.0.1.0")]
[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8")]

/// <summary>The zip inside this program, as a file of its own.</summary>
sealed class Part : Stream
{
    readonly Stream from; readonly long start, length; long at;
    public Part(Stream from, long start, long length) { this.from = from; this.start = start; this.length = length; }
    public override int Read(byte[] buffer, int offset, int count)
    {
        count = (int)Math.Min(count, length - at);
        if (count <= 0) return 0;
        from.Position = start + at;
        int n = from.Read(buffer, offset, count); at += n; return n;
    }
    public override long Seek(long offset, SeekOrigin origin) { at = origin == SeekOrigin.Begin ? offset : origin == SeekOrigin.Current ? at + offset : length + offset; return at; }
    public override long Position { get { return at; } set { at = value; } }
    public override long Length { get { return length; } }
    public override bool CanRead { get { return true; } }
    public override bool CanSeek { get { return true; } }
    public override bool CanWrite { get { return false; } }
    public override void Flush() { }
    public override void SetLength(long value) { throw new NotSupportedException(); }
    public override void Write(byte[] buffer, int offset, int count) { throw new NotSupportedException(); }
}

static class Setup
{
    static string target = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", Uninstaller.Name);
    static bool shortcuts = true;

    [STAThread]
    static int Main(string[] args)
    {
        bool silent = args.Contains("/silent");
        shortcuts = !args.Contains("/noshortcuts");
        int d = Array.IndexOf(args, "/dir");
        if (d >= 0 && d + 1 < args.Length) target = Path.GetFullPath(args[d + 1]).TrimEnd('\\');
        if (silent)
        {
            try { Install(p => { }); return 0; }
            catch (Exception exc) { File.WriteAllText(Path.Combine(Path.GetTempPath(), "umi-checker-setup-error.txt"), exc.ToString()); return 1; }
        }
        new Application().Run(Build());
        return 0;
    }

    static Window Build()
    {
        var title = new TextBlock { Text = "UMI Checker", FontSize = 24, FontWeight = FontWeights.SemiBold };
        var text = new TextBlock { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 8, 0, 18), Text = "Checks UMI gripper calibration videos on this computer. It installs for you only, needs about 600 MB, and works without internet." };
        var bar = new ProgressBar { Height = 8, Maximum = 1, Visibility = Visibility.Hidden };
        var button = new Button { Content = "Install", Padding = new Thickness(28, 9, 28, 9), HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(0, 18, 0, 0), IsDefault = true };
        var panel = new StackPanel { Margin = new Thickness(28) };
        foreach (UIElement e in new UIElement[] { title, text, bar, button }) panel.Children.Add(e);
        var window = new Window { Title = "UMI Checker Setup", Content = panel, Width = 480, SizeToContent = SizeToContent.Height, ResizeMode = ResizeMode.NoResize, WindowStartupLocation = WindowStartupLocation.CenterScreen, FontFamily = new FontFamily("Segoe UI"), FontSize = 14, Background = Brushes.White };
        using (var s = Assembly.GetExecutingAssembly().GetManifestResourceStream("icon.ico")) window.Icon = BitmapFrame.Create(s, BitmapCreateOptions.None, BitmapCacheOption.OnLoad);
        bool busy = false, done = false;
        window.Closing += (s, e) => { if (busy) e.Cancel = true; };
        button.Click += (s, e) =>
        {
            if (done) { System.Diagnostics.Process.Start(Path.Combine(target, Uninstaller.Name + ".exe")); window.Close(); return; }
            busy = true; button.IsEnabled = false; bar.Visibility = Visibility.Visible; text.Text = "Installing. This takes a minute or two.";
            new Thread(() =>
            {
                string error = null;
                try { Install(p => window.Dispatcher.BeginInvoke(new Action(() => bar.Value = p))); } catch (Exception exc) { error = exc.Message; }
                window.Dispatcher.Invoke(new Action(() =>
                {
                    busy = false; button.IsEnabled = true; done = error == null;
                    text.Text = done ? "Installed. You can open UMI Checker from the desktop or the Start menu." : "It could not be installed. " + error;
                    button.Content = done ? "Open UMI Checker" : "Try again";
                }));
            }) { IsBackground = true }.Start();
        };
        return window;
    }

    static void Install(Action<double> progress)
    {
        if (Uninstaller.AppIsOpen()) throw new InvalidOperationException("Close UMI Checker first.");
        if (Directory.Exists(target) && Directory.GetFileSystemEntries(target).Length > 0 && !File.Exists(Path.Combine(target, Uninstaller.Marker))
            && !Directory.Exists(Path.Combine(target, "umi-calibration-check", "results")))
            throw new InvalidOperationException("The folder " + target + " already holds other files.");
        Directory.CreateDirectory(target);
        var fresh = Path.Combine(target, "new");
        if (Directory.Exists(fresh)) Directory.Delete(fresh, true);
        using (var self = File.OpenRead(Assembly.GetExecutingAssembly().Location))
        {
            var tail = new byte[16];
            self.Seek(-16, SeekOrigin.End); self.Read(tail, 0, 16);
            if (Encoding.ASCII.GetString(tail, 8, 8) != "UMISETUP") throw new InvalidDataException("This setup file is incomplete. Download it again.");
            long length = BitConverter.ToInt64(tail, 0);
            using (var zip = new ZipArchive(new Part(self, self.Length - 16 - length, length)))
            {
                long total = Math.Max(1, zip.Entries.Sum(e => e.Length)), sofar = 0;
                var free = new DriveInfo(Path.GetPathRoot(target)).AvailableFreeSpace;
                if (free < total + 100000000) throw new IOException("There is not enough free space. It needs " + (total + 100000000) / 1000000 + " MB.");
                foreach (var entry in zip.Entries)
                {
                    var path = Path.GetFullPath(Path.Combine(fresh, entry.FullName));
                    if (!path.StartsWith(fresh + "\\") || entry.FullName.EndsWith("/")) continue;
                    Directory.CreateDirectory(Path.GetDirectoryName(path));
                    entry.ExtractToFile(path, true);
                    sofar += entry.Length; progress((double)sofar / total);
                }
            }
        }
        // Everything is unpacked, so now replace an older version. Past reports stay.
        File.WriteAllText(Path.Combine(target, Uninstaller.Marker), "Made by UMI Checker Setup. Uninstall it from Windows Settings, Apps.");
        Uninstaller.Clear(target);
        Move(fresh, target);
        Directory.Delete(fresh, true);

        var app = Path.Combine(target, Uninstaller.Name + ".exe");
        using (var key = Registry.CurrentUser.CreateSubKey(Uninstaller.Key))
        {
            key.SetValue("DisplayName", Uninstaller.Name); key.SetValue("DisplayVersion", "1.0.1"); key.SetValue("DisplayIcon", app);
            key.SetValue("InstallLocation", target); key.SetValue("UninstallString", "\"" + app + "\" /uninstall");
            key.SetValue("NoModify", 1); key.SetValue("NoRepair", 1); key.SetValue("EstimatedSize", 600000);
        }
        if (!shortcuts) return;
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        foreach (var file in Uninstaller.Shortcuts())
        {
            var link = shell.CreateShortcut(file);
            link.TargetPath = app; link.WorkingDirectory = target; link.Description = "Check UMI gripper calibration videos"; link.Save();
        }
    }

    static void Move(string from, string to)
    {
        foreach (var file in Directory.GetFiles(from)) { var goal = Path.Combine(to, Path.GetFileName(file)); File.Delete(goal); File.Move(file, goal); }
        foreach (var folder in Directory.GetDirectories(from))
        {
            var goal = Path.Combine(to, Path.GetFileName(folder));
            if (Directory.Exists(goal)) Move(folder, goal); else Directory.Move(folder, goal);
        }
    }
}
