using System;
using System.Collections.Concurrent;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Threading;

namespace TerrariaRLBridge.Common
{
    /// <summary>
    /// Loopback TCP server for the Python trainer. All socket work happens on
    /// background threads; the game thread only ever touches queues, so a slow or
    /// hung client can never block a frame.
    ///
    /// Each accepted connection gets its own immutable state object (streams +
    /// outgoing queue). That matters: a connection's read/write thread can be
    /// winding down while a NEW connection has already been accepted, and those
    /// stale threads must never close or clear the new connection's state - which
    /// is exactly the bug that used to eat the trainer's `reset` after a reconnect.
    /// </summary>
    internal sealed class WireServer
    {
        private const int MaxIncoming = 4096;
        private const int OutgoingCapacity = 512;

        private sealed class Conn
        {
            public TcpClient Tcp;
            public StreamReader Reader;
            public StreamWriter Writer;
            public BlockingCollection<string> Out;
            public volatile bool Closed;
            public long LastRxMs;
            public string Name;
        }

        private readonly ConcurrentQueue<string> _incoming = new ConcurrentQueue<string>();

        private TcpListener _listener;
        private Thread _acceptThread;
        private Conn _conn;

        private volatile bool _running;
        private volatile bool _connected;

        public bool Connected => _connected;
        public bool Running => _running;
        public int Port { get; private set; }
        public long LastRxMs { get { var c = _conn; return c == null ? 0 : Interlocked.Read(ref c.LastRxMs); } }

        /// <summary>
        /// Invoked on the accept thread right after a client attaches. The session
        /// uses it to send the handshake, so the handshake can never be delayed
        /// (or skipped) by the game loop being paused or not drawing.
        /// </summary>
        public Action ClientConnected { get; set; }

        public void Start(int port)
        {
            if (_running)
            {
                return;
            }

            Port = port;
            try
            {
                _listener = new TcpListener(IPAddress.Loopback, port);
                _listener.Start();
            }
            catch (Exception e)
            {
                RlLog.Error("cannot listen on 127.0.0.1:" + port + " - " + e.Message);
                _listener = null;
                return;
            }

            _running = true;
            _acceptThread = new Thread(AcceptLoop) { IsBackground = true, Name = "RLBridge-Accept" };
            _acceptThread.Start();
            RlLog.Info("listening on 127.0.0.1:" + port);
        }

        public void Stop()
        {
            _running = false;
            try
            {
                _listener?.Stop();
            }
            catch
            {
                // ignored
            }

            _listener = null;
            CloseConn(Interlocked.Exchange(ref _conn, null));
            RlLog.Info("listener stopped");
        }

        public void Dispose() => Stop();

        public bool TryReceive(out string line) => _incoming.TryDequeue(out line);

        public void Send(string line)
        {
            var c = _conn;
            if (line == null || c == null || c.Closed || !_running)
            {
                return;
            }

            if (!c.Out.TryAdd(line))
            {
                c.Out.TryTake(out _);
                c.Out.TryAdd(line);
            }
        }

        private void AcceptLoop()
        {
            var counter = 0;
            while (_running)
            {
                TcpClient client;
                try
                {
                    client = _listener.AcceptTcpClient();
                }
                catch
                {
                    break;
                }

                Attach(client, ++counter);
            }
        }

        private void Attach(TcpClient client, int number)
        {
            // Retire the previous connection *before* installing the new one.
            CloseConn(Interlocked.Exchange(ref _conn, null));
            DrainIncoming();

            Conn conn;
            try
            {
                client.NoDelay = true;
                var stream = client.GetStream();
                conn = new Conn
                {
                    Tcp = client,
                    Reader = new StreamReader(stream),
                    Writer = new StreamWriter(stream) { AutoFlush = false },
                    Out = new BlockingCollection<string>(new ConcurrentQueue<string>(), OutgoingCapacity),
                    Name = "#" + number + " " + client.Client.RemoteEndPoint,
                };
            }
            catch (Exception e)
            {
                RlLog.Error("attach failed: " + e.Message);
                try
                {
                    client.Close();
                }
                catch
                {
                    // ignored
                }

                return;
            }

            Interlocked.Exchange(ref conn.LastRxMs, Environment.TickCount64);
            Interlocked.Exchange(ref _conn, conn);
            _connected = true;

            new Thread(() => ReadLoop(conn)) { IsBackground = true, Name = "RLBridge-Read" }.Start();
            new Thread(() => WriteLoop(conn)) { IsBackground = true, Name = "RLBridge-Write" }.Start();
            RlLog.Info("client connected: " + conn.Name);

            try
            {
                ClientConnected?.Invoke();
            }
            catch (Exception e)
            {
                RlLog.Error("onClientConnected failed: " + e.Message);
            }
        }

        private void ReadLoop(Conn conn)
        {
            try
            {
                while (_running && !conn.Closed)
                {
                    var line = conn.Reader.ReadLine();
                    if (line == null)
                    {
                        break;
                    }

                    Interlocked.Exchange(ref conn.LastRxMs, Environment.TickCount64);
                    if (_incoming.Count < MaxIncoming)
                    {
                        _incoming.Enqueue(line);
                    }
                }
            }
            catch (Exception e)
            {
                if (_running && !conn.Closed)
                {
                    RlLog.Warn("read loop ended (" + conn.Name + "): " + e.Message);
                }
            }
            finally
            {
                CloseConn(conn);
            }
        }

        private void WriteLoop(Conn conn)
        {
            try
            {
                while (_running && !conn.Closed)
                {
                    if (conn.Out.TryTake(out var line, 100))
                    {
                        conn.Writer.Write(line);
                        conn.Writer.Write('\n');
                        conn.Writer.Flush();
                    }
                }
            }
            catch (Exception e)
            {
                if (_running && !conn.Closed)
                {
                    RlLog.Warn("write loop ended (" + conn.Name + "): " + e.Message);
                }
            }
            finally
            {
                CloseConn(conn);
            }
        }

        /// <summary>
        /// Close one specific connection. Only the thread that successfully
        /// detaches the *current* connection clears the shared state, so a stale
        /// thread winding down can never wipe out a newer connection.
        /// </summary>
        private void CloseConn(Conn conn)
        {
            if (conn == null)
            {
                return;
            }

            var wasCurrent = ReferenceEquals(Interlocked.CompareExchange(ref _conn, null, conn), conn);
            conn.Closed = true;
            try
            {
                conn.Tcp.Close();
            }
            catch
            {
                // ignored
            }

            while (conn.Out.TryTake(out _))
            {
            }

            if (wasCurrent)
            {
                _connected = false;
                DrainIncoming();
                RlLog.Info("client disconnected: " + conn.Name);
            }
        }

        private void DrainIncoming()
        {
            while (_incoming.TryDequeue(out _))
            {
            }
        }
    }
}
