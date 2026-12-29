// The window around the company's UMI calibration checker. It starts umi-calibration-check\check.py,
// which is never changed, and shows the report that it writes. Every verdict on screen is the checker's own.
using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using System.Windows.Threading;
using Path = System.IO.Path;
using Json = System.Collections.Generic.Dictionary<string, object>;

[assembly: AssemblyTitle("UMI Calibration Checker")]
[assembly: AssemblyProduct("UMI Calibration Checker")]
[assembly: AssemblyVersion("1.0.1.0")]
[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8")]

/// <summary>Everything started inside it ends with it, also when this app is closed or crashes.</summary>
sealed class Job : IDisposable
{
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr CreateJobObject(IntPtr a, string name);
    [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr job, int kind, IntPtr info, uint size);
    [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll")] static extern bool TerminateJobObject(IntPtr job, uint code);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
    [StructLayout(LayoutKind.Sequential)]
    struct Limits
    {
        public long ProcessTime, JobTime; public uint Flags; public UIntPtr MinSet, MaxSet; public uint Active;
        public UIntPtr Affinity; public uint Priority, Scheduling;
        public ulong R1, R2, R3, R4, R5, R6; public UIntPtr M1, M2, M3, M4;
    }
    IntPtr handle = CreateJobObject(IntPtr.Zero, null);
    public Job()
    {
        var limits = new Limits { Flags = 0x2000 }; // kill on close
        int size = Marshal.SizeOf(limits);
        IntPtr memory = Marshal.AllocHGlobal(size);
        Marshal.StructureToPtr(limits, memory, false);
        SetInformationJobObject(handle, 9, memory, (uint)size);
        Marshal.FreeHGlobal(memory);
    }
    public void Add(Process p) { AssignProcessToJobObject(handle, p.Handle); }
    public void Kill() { if (handle != IntPtr.Zero) TerminateJobObject(handle, 1); }
    public void Dispose() { if (handle != IntPtr.Zero) CloseHandle(handle); handle = IntPtr.Zero; }
}

sealed class Checker
{
    [DllImport("kernel32.dll")] static extern uint SetThreadExecutionState(uint flags);

    static readonly string Root = FindRoot();
    static readonly string Home = Path.Combine(Root, "umi-calibration-check");
    static readonly string Results = Path.Combine(Home, "results");
    static readonly string Tools = Path.Combine(Root, "system");

    static readonly Brush Green = Colour("#187A3C"), Red = Colour("#B3261E"), Amber = Colour("#8A5A00"), Grey = Colour("#5B6675");
    static readonly Brush PaleGreen = Colour("#E6F5EB"), PaleRed = Colour("#FCEBEA"), PaleAmber = Colour("#FFF4DC"), Line = Colour("#DDE1E7");

    readonly Window window;
    readonly List<string> chosen = new List<string>();
    readonly Dictionary<string, TextBlock> runLabels = new Dictionary<string, TextBlock>(StringComparer.OrdinalIgnoreCase);
    readonly DispatcherTimer clock = new DispatcherTimer { Interval = TimeSpan.FromSeconds(1) };
    readonly List<string> log = new List<string>();
    Stopwatch elapsed;
    Job job;
    bool stopping, fillingHistory;

    static string FindRoot()
    {
#if TEST
        return Environment.GetEnvironmentVariable("UMI_ROOT");
#else
        return Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
#endif
    }

    static Brush Colour(string hex) { var b = (Brush)new BrushConverter().ConvertFromString(hex); b.Freeze(); return b; }
    T Get<T>(string name) where T : class { return (T)window.FindName(name); }

    [STAThread]
    static void Main(string[] args)
    {
        if (args.Length == 1 && args[0] == "/uninstall") { Uninstaller.Run(Root); return; }
        bool first;
        using (var only = new Mutex(true, Uninstaller.MutexName
#if TEST
            + Guid.NewGuid()
#endif
            , out first))
        {
            if (!first) { MessageBox.Show("UMI Calibration Checker is already open.", "UMI Calibration Checker"); return; }
            if (!File.Exists(Path.Combine(Home, "check.py")))
            {
                MessageBox.Show("The checker files are missing. Keep this app inside its \"UMI Checker\" folder, and use a shortcut to open it from somewhere else.",
                    "UMI Calibration Checker", MessageBoxButton.OK, MessageBoxImage.Error);
                return;
            }
            var app = new Application();
            app.DispatcherUnhandledException += (s, e) =>
            {
                e.Handled = true;
#if TEST
                Console.WriteLine("UNHANDLED " + e.Exception); Environment.Exit(9);
#endif
                MessageBox.Show(e.Exception.Message, "Something went wrong", MessageBoxButton.OK, MessageBoxImage.Error);
            };
            app.Run(new Checker(args).window);
        }
    }

    Checker(string[] args)
    {
        var me = Assembly.GetExecutingAssembly();
        using (var s = me.GetManifestResourceStream("Window.xaml")) window = (Window)XamlReader.Load(s);
        using (var s = me.GetManifestResourceStream("icon.ico")) window.Icon = BitmapFrame.Create(s, BitmapCreateOptions.None, BitmapCacheOption.OnLoad);

        Get<Button>("NewButton").Click += (s, e) => { Get<ListBox>("History").SelectedItem = null; Show("NewPage"); };
        Get<Button>("GuideButton").Click += (s, e) => Open(Path.Combine(Home, "guide", "2026-12-29-UMI-board-guide-EN.pdf"));
        Get<Button>("GuideZhButton").Click += (s, e) => Open(Path.Combine(Home, "guide", "2026-12-29-UMI-board-guide-ZH.pdf"));
        Get<Button>("BoardButton").Click += (s, e) => Open(Path.Combine(Home, "guide", "charuco-board-A4.pdf"));
        Get<Button>("FilesButton").Click += (s, e) => ChooseFiles();
        Get<Button>("FolderButton").Click += (s, e) => ChooseFolder();
        Get<Button>("ClearButton").Click += (s, e) => { chosen.Clear(); ShowChosen(null); };
        Get<Button>("StartButton").Click += (s, e) => Start();
        Get<Button>("StopButton").Click += (s, e) => Stop();
        Get<ListBox>("History").SelectionChanged += (s, e) =>
        {
            var item = Get<ListBox>("History").SelectedItem as ListBoxItem;
            if (!fillingHistory && item != null) ShowResult((string)item.Tag);
        };
        window.DragEnter += (s, e) => Drag(e, true);
        window.DragOver += (s, e) => Drag(e, true);
        window.DragLeave += (s, e) => Drag(e, false);
        window.Drop += (s, e) =>
        {
            Drag(e, false);
            if (job == null && e.Data.GetDataPresent(DataFormats.FileDrop)) { Show("NewPage"); Add((string[])e.Data.GetData(DataFormats.FileDrop)); }
        };
        window.Closing += (s, e) =>
        {
            if (job == null) return;
            if (MessageBox.Show(window, "A check is still running. Stop it and close?", "UMI Calibration Checker", MessageBoxButton.YesNo, MessageBoxImage.Question) == MessageBoxResult.Yes)
            { stopping = true; job.Kill(); }
            else e.Cancel = true;
        };
        clock.Tick += (s, e) => ShowClock();
        ShowChosen(null);
        FillHistory(null);
#if TEST
        Tests.Hook(this, window, args);
#else
        if (args.Length > 0) Add(args);
#endif
    }

    // ---- Choosing videos

    void Drag(DragEventArgs e, bool over)
    {
        bool good = job == null && e.Data.GetDataPresent(DataFormats.FileDrop);
        e.Effects = good ? DragDropEffects.Copy : DragDropEffects.None;
        e.Handled = true;
        Get<Rectangle>("DropFrame").Fill = over && good ? Colour("#E3EDFC") : Brushes.White;
    }

    void ChooseFiles()
    {
        var dialog = new Microsoft.Win32.OpenFileDialog { Multiselect = true, Filter = "GoPro videos (*.MP4)|*.mp4", Title = "Choose the original GoPro videos" };
        if (dialog.ShowDialog(window) == true) Add(dialog.FileNames);
    }

    void ChooseFolder()
    {
        using (var dialog = new System.Windows.Forms.FolderBrowserDialog { Description = "Choose the folder with your GoPro videos. The SD card works too.", ShowNewFolderButton = false })
            if (dialog.ShowDialog() == System.Windows.Forms.DialogResult.OK) Add(new[] { dialog.SelectedPath });
    }

    static IEnumerable<string> Videos(string path)
    {
        if (File.Exists(path)) return IsVideo(path) ? new[] { Path.GetFullPath(path) } : new string[0];
        var found = new List<string>();
        try
        {
            found.AddRange(Directory.GetFiles(path).Where(IsVideo).OrderBy(f => f, StringComparer.OrdinalIgnoreCase));
            foreach (var folder in Directory.GetDirectories(path))
                if ((File.GetAttributes(folder) & (FileAttributes.ReparsePoint | FileAttributes.System)) == 0) found.AddRange(Videos(folder));
        }
        catch (UnauthorizedAccessException) { }
        catch (IOException) { }
        return found;
    }

    static bool IsVideo(string path)
    {
        return Path.GetExtension(path).Equals(".mp4", StringComparison.OrdinalIgnoreCase) && !Path.GetFileName(path).StartsWith(".");
    }

    public void Add(IEnumerable<string> paths)
    {
        var found = paths.SelectMany(Videos).ToList();
        var clashes = new List<string>();
        foreach (var file in found)
        {
            if (chosen.Contains(file, StringComparer.OrdinalIgnoreCase)) continue;
            // The checker names its pictures after the video, so two equal names would mix up.
            if (chosen.Any(c => Path.GetFileName(c).Equals(Path.GetFileName(file), StringComparison.OrdinalIgnoreCase))) clashes.Add(Path.GetFileName(file));
            else chosen.Add(file);
        }
        string message = null;
        if (found.Count == 0) message = "No MP4 videos there. The .LRV and .THM files are only previews and cannot be checked.";
        else if (clashes.Count > 0) message = "Not added, because a video with the same name is already in the list: " + string.Join(", ", clashes) + ". Check it separately.";
        ShowChosen(message);
    }

    void ShowChosen(string message)
    {
        var list = Get<StackPanel>("Chosen");
        list.Children.Clear();
        foreach (var file in chosen)
        {
            var path = file;
            var row = new DockPanel();
            var remove = new Button { Content = "Remove", Padding = new Thickness(10, 4, 10, 4) };
            remove.Click += (s, e) => { chosen.Remove(path); ShowChosen(null); };
            DockPanel.SetDock(remove, Dock.Right);
            row.Children.Add(remove);
            var text = new StackPanel();
            text.Children.Add(Text(Path.GetFileName(path), null, true));
            var where = Text(Path.GetDirectoryName(path), Grey, false); where.TextWrapping = TextWrapping.NoWrap; where.TextTrimming = TextTrimming.CharacterEllipsis;
            text.Children.Add(where);
            row.Children.Add(text);
            list.Children.Add(Card(row, null, 10));
        }
        Get<TextBlock>("Message").Text = message ?? "";
        Get<Button>("StartButton").IsEnabled = chosen.Count > 0;
        Get<Button>("StartButton").Content = chosen.Count == 0 ? "Start check" : chosen.Count == 1 ? "Check 1 video" : "Check " + chosen.Count + " videos";
        Get<Button>("ClearButton").Visibility = chosen.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    // ---- Running the checker

    /// <summary>The Python that the installer puts beside this app. Without one, uv fetches it.</summary>
    static string Bundled() { var file = Path.Combine(Root, "runtime", "python.exe"); return File.Exists(file) ? file : null; }

    static string FindUv()
    {
        var own = Path.Combine(Tools, "uv", "uv.exe");
        if (File.Exists(own)) return own;
        foreach (var folder in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(';'))
        {
            try { var file = Path.Combine(folder.Trim().Trim('"'), "uv.exe"); if (folder.Trim() != "" && File.Exists(file)) return file; }
            catch (ArgumentException) { }
        }
        return null;
    }

    public void Start()
    {
        if (job != null || chosen.Count == 0) return;
        var gone = chosen.Where(f => !File.Exists(f)).Select(Path.GetFileName).ToList();
        if (gone.Count > 0) { ShowChosen("Cannot find " + string.Join(", ", gone) + ". Is the SD card or drive still connected?"); return; }
        bool install = Bundled() == null && FindUv() == null;
        if (install && MessageBox.Show(window,
            "The checker needs a free tool called uv, by Astral. Download it now from https://astral.sh/uv ?\n\nuv then downloads Python 3.12 and the video libraries. It is about 200 MB in total, needs internet once, and stays inside the UMI Checker folder.",
            "First-time setup", MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes) return;

        var files = chosen.ToList();
        stopping = false; log.Clear(); runLabels.Clear();
        job = new Job();
        elapsed = Stopwatch.StartNew();
        var rows = Get<StackPanel>("RunRows");
        rows.Children.Clear();
        foreach (var file in files)
        {
            var row = new DockPanel();
            var state = Text("In progress", Grey, true);
            DockPanel.SetDock(state, Dock.Right);
            row.Children.Add(state); row.Children.Add(Text(Path.GetFileName(file), null, true));
            runLabels[Path.GetFileName(file)] = state;
            rows.Children.Add(Card(row, null, 14));
        }
        Get<TextBlock>("RunTitle").Text = files.Count == 1 ? "Checking 1 video" : "Checking " + files.Count + " videos";
        Get<TextBlock>("RunStatus").Text = install ? "Setting up for the first time" : "Starting the checker";
        Get<Button>("StopButton").IsEnabled = true;
        Get<Button>("NewButton").IsEnabled = false;
        Get<ListBox>("History").IsEnabled = false;
        ShowClock(); clock.Start(); Show("RunPage");
        SetThreadExecutionState(0x80000001); // the computer stays awake during a check
        var worker = new Thread(() => Work(files, install)) { IsBackground = true };
        worker.Start();
    }

    void Work(List<string> files, bool install)
    {
        string folder = null, error = null;
        var temp = Path.Combine(Tools, "tmp", Guid.NewGuid().ToString("N"));
        try
        {
            if (install)
            {
                Run("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -Command \"[Net.ServicePointManager]::SecurityProtocol = 'Tls12'; Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression\"", null);
                if (FindUv() == null && !stopping) throw new InvalidOperationException("The setup download did not finish. Check the internet connection and try again.");
            }
            if (!stopping)
            {
                Directory.CreateDirectory(temp);
                var before = new HashSet<string>(Folders());
                int code = Run(Bundled() ?? FindUv(), (Bundled() == null ? "run " : "") + "check.py " + string.Join(" ", files.Select(f => "\"" + f + "\"")), temp);
                // Exit code 1 also means that a video did not pass. A written report is the sign that the check ran.
                folder = Folders().Where(f => !before.Contains(f)).OrderBy(f => f).LastOrDefault();
                if (folder == null && !stopping) error = "The checker stopped before it made a report (code " + code + "). Your videos were not judged.";
            }
        }
        catch (Exception exc) { error = exc.Message; }
        try { if (Directory.Exists(temp)) Directory.Delete(temp, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        window.Dispatcher.BeginInvoke(new Action(() => Finish(folder, error)));
    }

    int Run(string program, string arguments, string temp)
    {
        var info = new ProcessStartInfo(program, arguments)
        {
            WorkingDirectory = Home, UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
        };
        info.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        // Another Python on this computer must not mix in.
        foreach (var name in new[] { "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV" }) info.EnvironmentVariables.Remove(name);
        info.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
        info.EnvironmentVariables["UV_INSTALL_DIR"] = Path.Combine(Tools, "uv");
        info.EnvironmentVariables["UV_NO_MODIFY_PATH"] = "1";
        info.EnvironmentVariables["UV_CACHE_DIR"] = Path.Combine(Tools, "cache");
        info.EnvironmentVariables["UV_PYTHON_INSTALL_DIR"] = Path.Combine(Tools, "python");
        if (temp != null) { info.EnvironmentVariables["TEMP"] = temp; info.EnvironmentVariables["TMP"] = temp; }
        using (var p = Process.Start(info))
        {
            job.Add(p);
            if (stopping) job.Kill();
            var errors = new Thread(() => { string l; while ((l = p.StandardError.ReadLine()) != null) Said(l); }) { IsBackground = true };
            errors.Start();
            string line;
            while ((line = p.StandardOutput.ReadLine()) != null) Said(line);
            errors.Join(); p.WaitForExit();
            return p.ExitCode;
        }
    }

    void Said(string line)
    {
        window.Dispatcher.BeginInvoke(new Action(() =>
        {
            if (line.Trim() == "") return;
            log.Add(line);
            var done = Regex.Match(line, "^(.+): (PASS|FAIL|COULD NOT CHECK)$");
            TextBlock label;
            if (done.Success && runLabels.TryGetValue(done.Groups[1].Value, out label)) { label.Text = done.Groups[2].Value; label.Foreground = Strong(done.Groups[2].Value); }
            else if (line.StartsWith("Checking ")) Get<TextBlock>("RunStatus").Text = "Looking for the board and the blocks, and measuring";
            else if (Regex.IsMatch(line, "^\\s*(downloading|Downloaded|Installed|installing)", RegexOptions.IgnoreCase)) Get<TextBlock>("RunStatus").Text = line.Trim();
        }));
    }

    void ShowClock()
    {
        Get<TextBlock>("RunInfo").Text = string.Format("Running for {0}:{1:00}. This usually takes 2 to 10 minutes. You can use other programs meanwhile.", (int)elapsed.Elapsed.TotalMinutes, elapsed.Elapsed.Seconds);
    }

    void Stop()
    {
        if (job == null || MessageBox.Show(window, "Stop this check? No report will be made.", "UMI Calibration Checker", MessageBoxButton.YesNo, MessageBoxImage.Question) != MessageBoxResult.Yes) return;
        StopNow();
    }

    public void StopNow()
    {
        if (job == null) return;
        stopping = true;
        Get<Button>("StopButton").IsEnabled = false;
        Get<TextBlock>("RunStatus").Text = "Stopping";
        job.Kill();
    }

    void Finish(string folder, string error)
    {
        clock.Stop(); job.Dispose(); job = null;
        SetThreadExecutionState(0x80000000);
        Get<Button>("NewButton").IsEnabled = true;
        Get<ListBox>("History").IsEnabled = true;
        if (folder != null)
        {
            chosen.Clear(); ShowChosen(null); FillHistory(folder); ShowResult(folder);
            if (!window.IsActive) Flash();
        }
        else if (error != null) ShowError(error);
        else { ShowChosen("The check was stopped. No report was made."); Show("NewPage"); }
#if TEST
        Tests.Finished(this, folder, error);
#endif
    }

    [DllImport("user32.dll")] static extern bool FlashWindow(IntPtr handle, bool invert);
    void Flash() { FlashWindow(new System.Windows.Interop.WindowInteropHelper(window).Handle, true); }

    // ---- Reports

    static IEnumerable<string> Folders()
    {
        return Directory.Exists(Results)
            ? Directory.GetDirectories(Results).Where(f => File.Exists(Path.Combine(f, "report.json")) && File.Exists(Path.Combine(f, "report.md")))
            : Enumerable.Empty<string>();
    }

    static bool Passed(string folder)
    {
        return File.ReadLines(Path.Combine(folder, "report.md"), Encoding.UTF8).First().Trim() == "# UMI calibration check: PASS";
    }

    static Json Read(string folder)
    {
        var text = File.ReadAllText(Path.Combine(folder, "report.json"), Encoding.UTF8);
        text = Regex.Replace(text, "(?m)^(\\s*(?:\"[^\"]*\": )?)-?(?:NaN|Infinity)(,?)\\s*$", "$1null$2"); // Python writes these, JSON has no such words
        return new JavaScriptSerializer { MaxJsonLength = int.MaxValue }.Deserialize<Json>(text);
    }

    static List<string> Strings(Json from, string key)
    {
        object value; from.TryGetValue(key, out value);
        var list = value as IEnumerable;
        return list == null || value is string ? new List<string>() : list.Cast<object>().Select(o => Convert.ToString(o)).ToList();
    }
    static string Str(Json from, string key) { object v; return from != null && from.TryGetValue(key, out v) && v != null ? Convert.ToString(v, System.Globalization.CultureInfo.InvariantCulture) : ""; }
    static Json Obj(Json from, string key) { object v; from.TryGetValue(key, out v); return v as Json; }
    static List<Json> Clips(Json report) { return ((IEnumerable)report["clips"]).Cast<Json>().ToList(); }

    static string When(string folder)
    {
        DateTime time; var name = Path.GetFileName(folder);
        return DateTime.TryParseExact(name, "yyyy-MM-dd-HHmmss", null, System.Globalization.DateTimeStyles.None, out time) ? time.ToString("d MMM yyyy, HH:mm") : name;
    }

    void FillHistory(string select)
    {
        var list = Get<ListBox>("History");
        fillingHistory = true;
        list.Items.Clear();
        foreach (var folder in Folders().OrderByDescending(f => f))
        {
            try
            {
                var text = new StackPanel { Margin = new Thickness(2, 5, 2, 5) };
                text.Children.Add(Text(When(folder), null, true));
                bool pass = Passed(folder);
                text.Children.Add(Text(pass ? "PASS" : "NOT COMPLETE", pass ? Green : Red, true));
                var names = Text(string.Join(", ", Clips(Read(folder)).Select(c => Str(c, "file"))), Grey, false);
                names.TextWrapping = TextWrapping.NoWrap; names.TextTrimming = TextTrimming.CharacterEllipsis; names.FontSize = 12;
                text.Children.Add(names);
                var item = new ListBoxItem { Content = text, Tag = folder };
                list.Items.Add(item);
                if (folder == select) list.SelectedItem = item;
            }
            catch (Exception) { } // a damaged old report must not keep the app from opening
        }
        fillingHistory = false;
    }

    public void ShowResult(string folder)
    {
        bool pass; List<Json> clips; List<string> missing;
        try { pass = Passed(folder); var report = Read(folder); clips = Clips(report); missing = Strings(report, "set"); }
        catch (Exception exc) { ShowError("This report could not be read: " + exc.Message); return; }

        var page = Get<StackPanel>("Result");
        page.Children.Clear();
        var banner = new StackPanel();
        var title = Text(pass ? "PASS: you can use these videos" : "NOT COMPLETE: you cannot use this set yet", pass ? Green : Red, true);
        title.FontSize = 24;
        banner.Children.Add(title);
        banner.Children.Add(Text("Checked " + When(folder), Grey, false));
        foreach (var item in missing) banner.Children.Add(Text(item, null, true));
        var again = clips.Where(c => Str(c, "verdict") == "FAIL").Select(c => Str(c, "file")).ToList();
        if (again.Count > 0)
        {
            var text = "Film again: " + string.Join(", ", again) + ".";
            if (clips.Any(c => Str(c, "verdict") == "PASS")) text += " The videos that passed do not need filming again.";
            banner.Children.Add(Text(text, null, false));
        }
        banner.Children.Add(Text("If the camera was taken off its gripper after filming, film both videos again. The checker cannot see that.", Grey, false));
        page.Children.Add(Card(banner, pass ? PaleGreen : PaleRed, 20));
        foreach (var clip in clips) page.Children.Add(ClipCard(clip, folder));

        var open = new Button { Content = "Open report folder", HorizontalAlignment = HorizontalAlignment.Left };
        open.Click += (s, e) => Open(folder);
        page.Children.Add(open);
        Get<ScrollViewer>("ResultPage").ScrollToTop();
        Show("ResultPage");
    }

    UIElement ClipCard(Json clip, string folder)
    {
        var verdict = Str(clip, "verdict");
        var box = new StackPanel();
        var head = new DockPanel();
        var badge = new Border { Background = Pale(verdict), CornerRadius = new CornerRadius(5), Padding = new Thickness(12, 4, 12, 4), Child = Text(verdict, Strong(verdict), true), VerticalAlignment = VerticalAlignment.Top };
        DockPanel.SetDock(badge, Dock.Right);
        head.Children.Add(badge);
        var kind = Str(clip, "kind");
        var name = Text(Str(clip, "file") + (kind == "" ? "" : "  (" + kind + ")"), null, true); name.FontSize = 18;
        head.Children.Add(name);
        box.Children.Add(head);

        var problems = Strings(clip, "problems");
        var settings = Obj(clip, "settings");
        foreach (var p in problems) box.Children.Add(Marked("Problem: ", p, Red));
        if (verdict != "PASS")
            foreach (var a in Advice(problems, verdict, Str(settings, "camera"))) box.Children.Add(Marked("What to do: ", a, Colour("#0B3D91")));
        foreach (var n in Strings(clip, "notes")) box.Children.Add(Marked("Advice only: ", n, Amber));

        var picture = Path.Combine(folder, Str(clip, "picture"));
        if (Str(clip, "picture") != "" && File.Exists(picture))
        {
            try
            {
                var source = new BitmapImage();
                source.BeginInit(); source.CacheOption = BitmapCacheOption.OnLoad; source.DecodePixelWidth = 1600; source.UriSource = new Uri(picture); source.EndInit();
                var image = new Image { Source = source, Stretch = Stretch.Uniform };
                System.Windows.Automation.AutomationProperties.SetName(image, "Moments of " + Str(clip, "file"));
                var button = new Button { Content = image, Padding = new Thickness(0), Margin = new Thickness(0, 12, 0, 0), ToolTip = "Open the full picture" };
                button.Click += (s, e) => Open(picture);
                box.Children.Add(button);
                if (kind == "board") box.Children.Add(Text("On the right, each blue dot is a place where the board was seen. Empty areas were not covered.", Grey, false));
            }
            catch (Exception) { box.Children.Add(Text("The picture could not be shown.", Grey, false)); }
        }
        var details = Details(clip, settings);
        if (details.Count > 0)
        {
            var list = new StackPanel { Margin = new Thickness(0, 6, 0, 0) };
            foreach (var d in details) list.Children.Add(Text(d, Grey, false));
            box.Children.Add(new Expander { Header = "Details", Content = list, Margin = new Thickness(0, 10, 0, 0) });
        }
        return Card(box, null, 18);
    }

    static List<string> Details(Json clip, Json settings)
    {
        var lines = new List<string>();
        if (settings != null)
        {
            lines.Add("Camera: " + Str(settings, "camera") + " " + Str(settings, "serial"));
            lines.Add("Video: " + string.Join(" x ", Strings(settings, "size")) + ", " + Str(settings, "fps") + " fps, " + Str(settings, "seconds") + " s, lens " + Str(settings, "lens")
                + ", stabilization " + (Str(settings, "stabilization") == "N" ? "off" : "reads " + Str(settings, "stabilization")));
        }
        var found = Obj(clip, "measured");
        if (found == null) return lines;
        if (Str(clip, "kind") == "board")
        {
            lines.Add("Board seen in " + Str(found, "pictures_with_board") + " of " + Str(found, "pictures") + " pictures checked");
            var parts = Obj(found, "corners_by_part");
            if (parts != null) lines.Add("Board corners per part: " + string.Join(", ", parts.Select(p => p.Key + " " + p.Value)));
            if (Str(found, "held_out_error_px") != "") lines.Add("Held-out error: " + Str(found, "held_out_error_px") + " px");
        }
        object holds;
        if (Str(found, "hand") != "") lines.Add("Gripper: " + Str(found, "hand"));
        if (found.TryGetValue("holds", out holds) && holds is IEnumerable)
            lines.Add("Holds: " + string.Join(", ", ((IEnumerable)holds).Cast<Json>().Select(h => (Str(h, "gap_mm") == "0" ? "closed" : Str(h, "gap_mm") + " mm") + " " + Str(h, "seconds") + " s")));
        return lines;
    }

    /// <summary>What the checker's own instructions (PROMPT.txt) say to do about each problem.</summary>
    static List<string> Advice(List<string> problems, string verdict, string camera)
    {
        var all = string.Join("\n", problems);
        var advice = new List<string>();
        Action<string, string> when = (pattern, text) => { if (Regex.IsMatch(all, pattern, RegexOptions.IgnoreCase)) advice.Add(text); };
        when("not an original GoPro|missing camera serial", "Copy the original file from the SD card again. A video exported from the phone app or edited cannot be checked.");
        when("stabilization", "Set HyperSmooth to Off and film again. This video cannot be repaired.");
        if (camera == "HERO11 Black" || camera == "HERO13 Black")
            when("^Record the|lens setting", "Set the camera to 8:7, 4K, 60 fps, Wide lens, zoom 1.0x.");
        when("does not cover|parts of the picture|nearer to the edge", "Move the camera so that the board reaches the empty parts of the picture, and the corners. The filming guide shows the 9 positions.");
        when("tilt the board", "Tilt the camera or the board in every direction at each position. Do not only look straight at it.");
        when("held-out error", "Glue the board to something flat, check that it was printed at the right proportions, add light and move slowly.");
        when("too few (consistent )?views", "Show the board in all 9 positions of the filming guide, slowly and in good light.");
        when("finger tags|both tags", "Clean the two tags on the gripper fingers and keep hands away from them.");
        when("held still long|no tag was read|too short|not steady|three gaps|kept still|block reads as|cannot tell",
            "Close the gripper on each block (10, 20, 40, 60, 80 mm) and hold still for 3 seconds. Also hold it fully closed, with nothing in it, for 3 seconds.");
        if (verdict == "COULD NOT CHECK" && advice.Count == 0)
            advice.Add("This is not a pass. Copy the original file from the SD card and check it again. If it happens again, show this message to whoever gave you the checker.");
        return advice;
    }

    void ShowError(string message)
    {
        var page = Get<StackPanel>("Result");
        page.Children.Clear();
        var box = new StackPanel();
        var title = Text("The check did not finish", Red, true); title.FontSize = 24;
        box.Children.Add(title);
        box.Children.Add(Text(message, null, false));
        if (log.Count > 0)
            box.Children.Add(new TextBox { Text = string.Join("\n", log.Skip(Math.Max(0, log.Count - 40))), IsReadOnly = true, TextWrapping = TextWrapping.Wrap, FontFamily = new FontFamily("Consolas"), FontSize = 12, Margin = new Thickness(0, 12, 0, 0), Padding = new Thickness(8) });
        page.Children.Add(Card(box, PaleRed, 20));
        Show("ResultPage");
    }

    // ---- Small pieces

    void Show(string page)
    {
        foreach (var name in new[] { "NewPage", "RunPage", "ResultPage" })
            Get<FrameworkElement>(name).Visibility = name == page ? Visibility.Visible : Visibility.Collapsed;
    }

    static Brush Strong(string verdict) { return verdict == "PASS" ? Green : verdict == "FAIL" ? Red : Amber; }
    static Brush Pale(string verdict) { return verdict == "PASS" ? PaleGreen : verdict == "FAIL" ? PaleRed : PaleAmber; }

    static TextBlock Text(string text, Brush colour, bool bold)
    {
        var block = new TextBlock { Text = text, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 2, 0, 2) };
        if (colour != null) block.Foreground = colour;
        if (bold) block.FontWeight = FontWeights.SemiBold;
        return block;
    }

    static TextBlock Marked(string label, string text, Brush colour)
    {
        var block = Text("", null, false);
        block.Margin = new Thickness(0, 8, 0, 0);
        block.Inlines.Add(new System.Windows.Documents.Run(label) { Foreground = colour, FontWeight = FontWeights.SemiBold });
        block.Inlines.Add(new System.Windows.Documents.Run(text));
        return block;
    }

    static Border Card(UIElement child, Brush background, double padding)
    {
        return new Border { Child = child, Background = background ?? Brushes.White, BorderBrush = Line, BorderThickness = new Thickness(1), CornerRadius = new CornerRadius(8), Padding = new Thickness(padding), Margin = new Thickness(0, 0, 0, 12) };
    }

    void Open(string path)
    {
        try { Process.Start(new ProcessStartInfo(path) { UseShellExecute = true }); }
        catch (Exception exc) { MessageBox.Show(window, "Could not open " + path + "\n\n" + exc.Message, "UMI Calibration Checker"); }
    }
}
