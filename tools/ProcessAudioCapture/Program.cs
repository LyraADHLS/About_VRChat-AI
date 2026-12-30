using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;

namespace ProcessAudioCapture;

internal static class Program
{
    private const uint ProcessLoopbackIncludeTargetProcessTree = 0;
    private const int AudioClientActivationTypeProcessLoopback = 1;
    private const string ProcessLoopbackDevice = @"VAD\Process_Loopback";
    private const uint AudioClientStreamFlagsLoopback = 0x00020000;
    private const uint AudioClientStreamFlagsEventCallback = 0x00040000;
    private const uint AudioClientStreamFlagsAutoConvertPcm = 0x80000000;
    private const uint AudioClientBufferFlagsSilent = 0x00000002;
    private const ushort VtBlob = 65;
    private const uint WaitObject0 = 0;
    private const uint WaitTimeout = 258;
    private const int Infinite = -1;

    private static readonly Guid IidAudioClient =
        new("1CB9AD4C-DBFA-4C32-B178-C2F568A703B2");
    private static readonly Guid IidAudioCaptureClient =
        new("C8ADBD64-E71E-48A0-A4DE-185C395CD317");

    public static int Main(string[] args)
    {
        Console.Error.WriteLine("process-audio-capture 1.1");

        if (!TryParseArguments(args, out var pid, out var sampleRate, out var parentPid))
        {
            Console.Error.WriteLine(
                "usage: process-audio-capture --pid <process-id> " +
                "[--sample-rate <8000-192000>] [--parent-pid <process-id>]"
            );
            return 2;
        }

        try
        {
            using var target = Process.GetProcessById(pid);
            // Closing the AI console can skip Python cleanup while the game stays open.
            using var parent = parentPid == 0 ? null : Process.GetProcessById(parentPid);
            Console.Error.WriteLine($"target={target.ProcessName} pid={pid}");

            using var capture = new ProcessLoopbackCapture(pid, sampleRate);
            using var stdout = Console.OpenStandardOutput();
            var format = capture.Initialize(stdout);
            Console.Error.WriteLine(
                $"format=sample_rate:{format.SampleRate} channels:{format.Channels} " +
                $"bits:{format.BitsPerSample} float:{format.IsFloat} block_align:{format.BlockAlign}"
            );

            using var stop = new CancellationTokenSource();
            Console.CancelKeyPress += (_, eventArgs) =>
            {
                eventArgs.Cancel = true;
                stop.Cancel();
            };

            capture.Run(
                frame =>
                {
                    WriteFrame(stdout, frame.AsSpan());
                },
                stop.Token,
                () => target.HasExited || parent?.HasExited == true
            );

            return 0;
        }
        catch (Exception exc)
        {
            Console.Error.WriteLine($"error={exc.GetType().Name}: {exc.Message}");
            Console.Error.WriteLine(exc);
            return 1;
        }
    }

    private static bool TryParseArguments(
        string[] args,
        out int pid,
        out uint sampleRate,
        out int parentPid
    )
    {
        pid = 0;
        parentPid = 0;
        sampleRate = 44100;
        for (var index = 0; index < args.Length; index++)
        {
            if (args[index] == "--pid" && index + 1 < args.Length)
            {
                int.TryParse(args[index + 1], out pid);
                index++;
            }
            else if (args[index] == "--sample-rate" && index + 1 < args.Length)
            {
                uint.TryParse(args[index + 1], out sampleRate);
                index++;
            }
            else if (args[index] == "--parent-pid")
            {
                if (++index >= args.Length || !int.TryParse(args[index], out parentPid) || parentPid <= 0)
                    return false;
            }
        }
        return pid > 0 && sampleRate >= 8000 && sampleRate <= 192000;
    }

    private static void WriteFrame(Stream output, ReadOnlySpan<byte> frame)
    {
        Span<byte> prefix = stackalloc byte[4];
        BitConverter.TryWriteBytes(prefix, (uint)frame.Length);
        output.Write(prefix);
        output.Write(frame);
        output.Flush();
    }

    private sealed class ProcessLoopbackCapture : IDisposable
    {
        private readonly int _pid;
        private readonly uint _sampleRate;
        private object? _audioClientObject;
        private IAudioClient? _audioClient;
        private IAudioCaptureClient? _captureClient;
        private IntPtr _formatPointer;
        private IntPtr _eventHandle;

        public ProcessLoopbackCapture(int pid, uint sampleRate)
        {
            _pid = pid;
            _sampleRate = sampleRate;
        }

        public WaveFormatInfo Initialize(Stream output)
        {
            var parameters = new AudioClientActivationParams
            {
                ActivationType = AudioClientActivationTypeProcessLoopback,
                ProcessLoopbackParams = new AudioClientProcessLoopbackParams
                {
                    TargetProcessId = (uint)_pid,
                    ProcessLoopbackMode = ProcessLoopbackIncludeTargetProcessTree,
                },
            };

            var parameterSize = Marshal.SizeOf<AudioClientActivationParams>();
            var parameterPointer = Marshal.AllocHGlobal(parameterSize);
            Marshal.StructureToPtr(parameters, parameterPointer, false);

            try
            {
                var activationParams = new PropVariant
                {
                    vt = VtBlob,
                    blob = new Blob
                    {
                        cbSize = (uint)parameterSize,
                        pBlobData = parameterPointer,
                    },
                };
                var handler = new ActivationHandler();
                var iid = IidAudioClient;
                var hr = ActivateAudioInterfaceAsync(
                    ProcessLoopbackDevice,
                    ref iid,
                    ref activationParams,
                    handler,
                    out var operation
                );
                Marshal.ThrowExceptionForHR(hr);
                if (operation is null)
                {
                    throw new InvalidOperationException("activation operation was null");
                }

                try
                {
                    if (!handler.Completed.Wait(TimeSpan.FromSeconds(10)))
                    {
                        throw new TimeoutException("process audio activation timed out");
                    }
                }
                finally
                {
                    Marshal.ReleaseComObject(operation);
                }

                Marshal.ThrowExceptionForHR(handler.Result);
                _audioClientObject = handler.Interface ??
                    throw new InvalidOperationException("activation returned no interface");
                _audioClient = (IAudioClient)_audioClientObject;
            }
            finally
            {
                Marshal.FreeHGlobal(parameterPointer);
            }

            const ushort channels = 2;
            const ushort bitsPerSample = 16;
            const ushort blockAlign = channels * bitsPerSample / 8;
            var waveFormat = new WaveFormatEx
            {
                FormatTag = 1,
                Channels = channels,
                SamplesPerSecond = _sampleRate,
                AvgBytesPerSecond = _sampleRate * blockAlign,
                BlockAlign = blockAlign,
                BitsPerSample = bitsPerSample,
                CbSize = 0,
            };
            _formatPointer = Marshal.AllocHGlobal(
                Marshal.SizeOf<WaveFormatEx>()
            );
            Marshal.StructureToPtr(waveFormat, _formatPointer, false);
            var format = WaveFormatInfo.FromPointer(_formatPointer);

            Marshal.ThrowExceptionForHR(
                _audioClient.Initialize(
                    AudioClientShareMode.Shared,
                    AudioClientStreamFlagsLoopback |
                    AudioClientStreamFlagsEventCallback |
                    AudioClientStreamFlagsAutoConvertPcm,
                    0,
                    0,
                    _formatPointer,
                    IntPtr.Zero
                )
            );

            var iidCapture = IidAudioCaptureClient;
            Marshal.ThrowExceptionForHR(
                _audioClient.GetService(ref iidCapture, out var captureObject)
            );
            _captureClient = (IAudioCaptureClient)captureObject;

            _eventHandle = CreateEvent(IntPtr.Zero, false, false, null);
            if (_eventHandle == IntPtr.Zero)
            {
                throw new InvalidOperationException("failed to create audio event");
            }
            Marshal.ThrowExceptionForHR(
                _audioClient.SetEventHandle(_eventHandle)
            );
            Marshal.ThrowExceptionForHR(_audioClient.Start());

            Console.Error.WriteLine("capture=started");
            WriteStreamHeader(output, format);
            return format;
        }

        public void Run(
            Action<byte[]> onFrame,
            CancellationToken cancellationToken,
            Func<bool> shouldExit
        )
        {
            if (_audioClient is null || _captureClient is null)
            {
                throw new InvalidOperationException("capture is not initialized");
            }

            var waitTimeout = 200u;
            while (!cancellationToken.IsCancellationRequested)
            {
                if (shouldExit())
                {
                    Console.Error.WriteLine("target-or-parent-exited");
                    break;
                }

                var wait = WaitForSingleObject(_eventHandle, waitTimeout);
                if (wait == WaitTimeout)
                {
                    continue;
                }
                if (wait != WaitObject0)
                {
                    throw new InvalidOperationException(
                        $"audio event wait failed: {wait}"
                    );
                }

                while (true)
                {
                    Marshal.ThrowExceptionForHR(
                        _captureClient.GetNextPacketSize(out var packetFrames)
                    );
                    if (packetFrames == 0)
                    {
                        break;
                    }

                    Marshal.ThrowExceptionForHR(
                        _captureClient.GetBuffer(
                            out var dataPointer,
                            out var frames,
                            out var flags,
                            out _,
                            out _
                        )
                    );
                    var frame = new byte[
                        checked((int)(frames * (uint)_formatPointerBlockAlign()))
                    ];
                    if ((flags & AudioClientBufferFlagsSilent) == 0)
                    {
                        Marshal.Copy(dataPointer, frame, 0, frame.Length);
                    }
                    Marshal.ThrowExceptionForHR(
                        _captureClient.ReleaseBuffer(frames)
                    );
                    if (frame.Length > 0)
                    {
                        onFrame(frame);
                    }
                }
            }

            Marshal.ThrowExceptionForHR(_audioClient.Stop());
            Console.Error.WriteLine("capture=stopped");
        }

        private int _formatPointerBlockAlign()
        {
            return WaveFormatInfo.FromPointer(_formatPointer).BlockAlign;
        }

        public void Dispose()
        {
            if (_eventHandle != IntPtr.Zero)
            {
                CloseHandle(_eventHandle);
                _eventHandle = IntPtr.Zero;
            }
            if (_formatPointer != IntPtr.Zero)
            {
                Marshal.FreeCoTaskMem(_formatPointer);
                _formatPointer = IntPtr.Zero;
            }
            if (_audioClientObject is not null)
            {
                Marshal.ReleaseComObject(_audioClientObject);
                _audioClientObject = null;
                _audioClient = null;
            }
        }
    }

    private static void WriteStreamHeader(Stream output, WaveFormatInfo format)
    {
        using var writer = new BinaryWriter(output, System.Text.Encoding.UTF8, leaveOpen: true);
        writer.Write(new byte[] { (byte)'P', (byte)'A', (byte)'C', (byte)'1' });
        writer.Write((uint)format.SampleRate);
        writer.Write((ushort)format.Channels);
        writer.Write((ushort)format.BitsPerSample);
        writer.Write((ushort)format.BlockAlign);
        writer.Write((ushort)(format.IsFloat ? 1 : 0));
        writer.Flush();
    }

    [ComVisible(true)]
    [ClassInterface(ClassInterfaceType.None)]
    private sealed class ActivationHandler : IActivateAudioInterfaceCompletionHandler
    {
        public ManualResetEventSlim Completed { get; } = new(false);
        public object? Interface { get; private set; }
        public int Result { get; private set; } = unchecked((int)0x80004005);

        public void ActivateCompleted(
            IActivateAudioInterfaceAsyncOperation activateOperation
        )
        {
            try
            {
                var hr = activateOperation.GetActivateResult(
                    out var activationResult,
                    out var activatedInterface
                );
                Result = hr < 0 ? hr : activationResult;
                Interface = activatedInterface;
            }
            catch (Exception exc)
            {
                Result = exc.HResult;
            }
            finally
            {
                Completed.Set();
            }
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AudioClientActivationParams
    {
        public int ActivationType;
        public AudioClientProcessLoopbackParams ProcessLoopbackParams;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AudioClientProcessLoopbackParams
    {
        public uint TargetProcessId;
        public uint ProcessLoopbackMode;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    private struct WaveFormatEx
    {
        public ushort FormatTag;
        public ushort Channels;
        public uint SamplesPerSecond;
        public uint AvgBytesPerSecond;
        public ushort BlockAlign;
        public ushort BitsPerSample;
        public ushort CbSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Blob
    {
        public uint cbSize;
        public IntPtr pBlobData;
    }

    [StructLayout(LayoutKind.Explicit)]
    private struct PropVariant
    {
        [FieldOffset(0)]
        public ushort vt;

        [FieldOffset(8)]
        public Blob blob;
    }

    private readonly record struct WaveFormatInfo(
        ushort FormatTag,
        ushort Channels,
        uint SampleRate,
        uint AvgBytesPerSecond,
        ushort BlockAlign,
        ushort BitsPerSample,
        bool IsFloat
    )
    {
        public static WaveFormatInfo FromPointer(IntPtr pointer)
        {
            if (pointer == IntPtr.Zero)
            {
                throw new ArgumentNullException(nameof(pointer));
            }

            var formatTag = (ushort)Marshal.ReadInt16(pointer, 0);
            var channels = (ushort)Marshal.ReadInt16(pointer, 2);
            var sampleRate = (uint)Marshal.ReadInt32(pointer, 4);
            var avgBytesPerSecond = (uint)Marshal.ReadInt32(pointer, 8);
            var blockAlign = (ushort)Marshal.ReadInt16(pointer, 12);
            var bitsPerSample = (ushort)Marshal.ReadInt16(pointer, 14);

            var isFloat = formatTag == 3;
            if (formatTag == unchecked((ushort)0xFFFE))
            {
                var subFormat = Marshal.PtrToStructure<Guid>(pointer + 24);
                isFloat = subFormat == new Guid(
                    "00000003-0000-0010-8000-00AA00389B71"
                );
            }

            return new WaveFormatInfo(
                formatTag,
                channels,
                sampleRate,
                avgBytesPerSecond,
                blockAlign,
                bitsPerSample,
                isFloat
            );
        }
    }

    private enum AudioClientShareMode
    {
        Shared = 0,
        Exclusive = 1,
    }

    [ComImport]
    [Guid("41D949AB-9862-444A-80F6-C261334DA5EB")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IActivateAudioInterfaceCompletionHandler
    {
        void ActivateCompleted(
            IActivateAudioInterfaceAsyncOperation activateOperation
        );
    }

    [ComImport]
    [Guid("72A22D78-CDE4-431D-B8CC-843A71199B6D")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IActivateAudioInterfaceAsyncOperation
    {
        [PreserveSig]
        int GetActivateResult(
            out int activateResult,
            [MarshalAs(UnmanagedType.IUnknown)] out object activatedInterface
        );
    }

    [ComImport]
    [Guid("1CB9AD4C-DBFA-4C32-B178-C2F568A703B2")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IAudioClient
    {
        [PreserveSig]
        int Initialize(
            AudioClientShareMode shareMode,
            uint streamFlags,
            long bufferDuration,
            long periodicity,
            IntPtr format,
            IntPtr audioSessionGuid
        );

        [PreserveSig]
        int GetBufferSize(out uint bufferFrameCount);

        [PreserveSig]
        int GetStreamLatency(out long latency);

        [PreserveSig]
        int GetCurrentPadding(out uint padding);

        [PreserveSig]
        int IsFormatSupported(
            AudioClientShareMode shareMode,
            IntPtr format,
            out IntPtr closestMatch
        );

        [PreserveSig]
        int GetMixFormat(out IntPtr deviceFormat);

        [PreserveSig]
        int GetDevicePeriod(out long defaultPeriod, out long minimumPeriod);

        [PreserveSig]
        int Start();

        [PreserveSig]
        int Stop();

        [PreserveSig]
        int Reset();

        [PreserveSig]
        int SetEventHandle(IntPtr eventHandle);

        [PreserveSig]
        int GetService(
            ref Guid interfaceId,
            [MarshalAs(UnmanagedType.IUnknown)] out object service
        );
    }

    [ComImport]
    [Guid("C8ADBD64-E71E-48A0-A4DE-185C395CD317")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IAudioCaptureClient
    {
        [PreserveSig]
        int GetBuffer(
            out IntPtr data,
            out uint frames,
            out uint flags,
            out ulong devicePosition,
            out ulong qpcPosition
        );

        [PreserveSig]
        int ReleaseBuffer(uint frames);

        [PreserveSig]
        int GetNextPacketSize(out uint frames);
    }

    [DllImport("Mmdevapi.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int ActivateAudioInterfaceAsync(
        [MarshalAs(UnmanagedType.LPWStr)] string deviceInterfacePath,
        ref Guid interfaceId,
        ref PropVariant activationParams,
        [MarshalAs(UnmanagedType.Interface)]
        IActivateAudioInterfaceCompletionHandler completionHandler,
        out IActivateAudioInterfaceAsyncOperation activationOperation
    );

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr CreateEvent(
        IntPtr eventAttributes,
        bool manualReset,
        bool initialState,
        string? name
    );

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr handle);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint WaitForSingleObject(IntPtr handle, uint milliseconds);
}
