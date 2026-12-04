// A starter solver (contract sim-solver 1.10): replace what it computes, keep what it reads and writes.
//
// It reads the run folder the runner made (its working directory):
//   in/run.json       the run's id, level and hashes, and this solver's id, version, hash and method
//   in/scenario.json  the scenario, with every input filled in (defaults included)
//   in/model/*.json   the model exports solver.json's "needs" asked for (here: spaces.json)
// and writes out/: one item per output solver.json declares, and out/result.json last, naming them.
// Here: every room's air over one day, an hour a frame, swinging around inside_c by swing_c.
// Run it with `lite-step sim run <scenario>`; the runner checks out/ against the contract.

using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

const int Hours = 24;
var started = Stopwatch.StartNew();
var info = Read("in/run.json");
var scenario = Read("in/scenario.json");
var spaces = Read("in/model/spaces.json");
double inside = Number(scenario["inputs"]?["inside_c"], "inputs.inside_c");
double swing = Number(scenario["inputs"]?["swing_c"], "inputs.swing_c");
var items = spaces["items"] as JsonArray ?? new JsonArray();
if (items.Count == 0)
    Refuse("spaces", "the model has no rooms (IfcSpace): there is nothing to give a temperature");

var rooms = new JsonArray();
foreach (var room in items)
{
    double[] lo = { double.MaxValue, double.MaxValue }, hi = { double.MinValue, double.MinValue };
    foreach (var p in room!["outline"] as JsonArray ?? new JsonArray())
        for (int k = 0; k < 2; k++)
        {
            double v = Number(p![k], "spaces.items[].outline");
            lo[k] = Math.Min(lo[k], v);
            hi[k] = Math.Max(hi[k], v);
        }
    double floor = Number(room["floorM"], "spaces.items[].floorM"), height = Number(room["heightM"], "spaces.items[].heightM");
    rooms.Add(new JsonObject
    {
        ["ref"] = room["ref"]!.GetValue<string>(), ["globalId"] = room["globalId"]!.GetValue<string>(),
        ["boxM"] = new JsonObject { ["min"] = new JsonArray(lo[0], lo[1], floor), ["max"] = new JsonArray(hi[0], hi[1], floor + height) },
    });
}
// What a solver computes goes here. Each frame is an hour; each column a room, in the order of air/spaces.json.
var values = new float[Hours * rooms.Count];
for (int h = 0; h < Hours; h++)
    for (int r = 0; r < rooms.Count; r++)
        values[h * rooms.Count + r] = (float)(inside + swing * Math.Sin(2.0 * Math.PI * (h - 9.0) / Hours));
float low = values.Min(), high = values.Max();

Write("out/air/spaces.json", Encoding.UTF8.GetBytes(rooms.ToJsonString(new JsonSerializerOptions { WriteIndented = true })));
Write("out/air/frames.npy", NpyF4(values, Hours, rooms.Count));
var events = new StringBuilder();
events.Append(new JsonObject { ["t"] = 0.0, ["kind"] = "assumed",
    ["text"] = $"a starter solver: every room follows the same day around {inside.ToString(CultureInfo.InvariantCulture)} °C" }.ToJsonString()).Append('\n');
foreach (var r in rooms)
{
    string name = r!["ref"]!.GetValue<string>();
    // An event's t is in seconds, as the frames' time is: the last frame is at (Hours - 1) hours.
    events.Append(new JsonObject { ["t"] = (Hours - 1) * 3600.0, ["kind"] = "room", ["ref"] = name,
        ["text"] = $"{name}: {high.ToString("F1", CultureInfo.InvariantCulture)} °C at its warmest" }.ToJsonString()).Append('\n');
}
Write("out/events.jsonl", Encoding.UTF8.GetBytes(events.ToString()));
var solver = info["solver"]!;
var result = new JsonObject
{
    ["result"] = "1.0", ["runId"] = info["runId"]!.DeepClone(), ["title"] = scenario["title"]!.DeepClone(),
    ["sim"] = new JsonObject
    {
        ["solver"] = solver["id"]!.DeepClone(), ["version"] = solver["version"]!.DeepClone(), ["solverSha256"] = solver["sha256"]!.DeepClone(),
        ["level"] = info["level"]!.DeepClone(), ["method"] = solver["method"]!.DeepClone(), ["scenario"] = scenario["name"]!.DeepClone(),
        ["scenarioSha256"] = info["scenarioSha256"]!.DeepClone(), ["modelCommit"] = info["modelCommit"]!.DeepClone(),
        ["inputsSha256"] = info["inputsSha256"]!.DeepClone(), ["device"] = "cpu", ["wallS"] = started.Elapsed.TotalSeconds,
    },
    ["frame"] = "z-up", ["units"] = "m", ["storeys"] = spaces["storeys"]?.DeepClone() ?? new JsonArray(),
    ["time"] = new JsonObject { ["t0"] = 0.0, ["dt"] = 3600.0, ["frames"] = Hours, ["complete"] = true },
    ["compression"] = "none", ["grid"] = null,
    ["items"] = new JsonArray(
        new JsonObject
        {
            ["id"] = "air", ["kind"] = "field", ["on"] = "space", ["quantity"] = "air_temperature", ["unit"] = "degC", ["dtype"] = "<f4",
            ["scale"] = 1.0, ["offset"] = 0.0, ["range"] = new JsonArray((double)low, (double)high), ["spaces"] = "air/spaces.json",
        },
        new JsonObject { ["id"] = "events", ["kind"] = "events", ["file"] = "events.jsonl" }),
};
Write("out/result.json", Encoding.UTF8.GetBytes(result.ToJsonString(new JsonSerializerOptions { WriteIndented = true })));
return 0;

// A float32 array in the .npy format (version 1.0), little-endian, C order: shape (rows, columns).
static byte[] NpyF4(float[] values, int rows, int columns)
{
    var header = new StringBuilder($"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {columns}), }}");
    while ((10 + header.Length + 1) % 64 != 0)
        header.Append(' '); // the data starts on a 64-byte boundary
    header.Append('\n');
    if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("the .npy writer here writes little-endian only");
    using var bytes = new MemoryStream();
    bytes.Write(new byte[] { 0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1, 0 });
    bytes.Write(BitConverter.GetBytes((ushort)header.Length));
    bytes.Write(Encoding.ASCII.GetBytes(header.ToString()));
    foreach (var v in values)
        bytes.Write(BitConverter.GetBytes(v));
    return bytes.ToArray();
}

static JsonNode Read(string path)
{
    try { return JsonNode.Parse(File.ReadAllText(path)) ?? Refuse(path, "is empty"); }
    catch (IOException e) { return Refuse(path, $"cannot be read ({e.Message})"); }
    catch (JsonException e) { return Refuse(path, $"is not JSON ({e.Message})"); }
}

static void Write(string path, byte[] bytes)
{
    Directory.CreateDirectory(Path.GetDirectoryName(path)!);
    File.WriteAllBytes(path, bytes);
}

static double Number(JsonNode? v, string at)
{
    try { return v!.GetValue<double>(); }
    catch (Exception) { Refuse(at, "must be a number"); return 0; }
}

static JsonNode Refuse(string at, string reason)
{
    Console.Error.WriteLine($"{at}: {reason}");
    Environment.Exit(1);
    return null!;
}
