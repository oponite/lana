"""read_line (D066): stdin lines for long-lived worker programs under `lana run`, plus its
refusals. Uses only the standard library.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-read-line-"))

ECHO = """let line = read_line();
while (line != null) {
    print(string_concat("[", string_concat(line, "]")));
    line = read_line();
}
print("END");
"""


def program(name, source):
    path = WORK / name
    path.write_text(source)
    return str(path)


def run(path, stdin, *flags):
    return subprocess.run([CLI, "run", path, *flags], input=stdin, capture_output=True, timeout=120)


echo = program("echo.lana", ECHO)

# Two lines, then null; CRLF; an empty line is "" and not null; a final line without \n.
result = run(echo, b"one\ntwo\r\n\nlast")
assert result.returncode == 0, result
assert result.stdout == b"[one]\n[two]\n[]\n[last]\nEND\n", result.stdout
# Empty input is null at once; a lone \r without \n stays in the line.
assert run(echo, b"").stdout == b"END\n"
assert run(echo, b"a\rb\n").stdout == b"[a\rb]\nEND\n"

# Invalid UTF-8 fails with LANA_ERR_FORMAT and prints nothing.
result = run(echo, b"\xff\xfe\n")
assert result.returncode != 0 and result.stdout == b"", result
assert b"LANA_ERR_FORMAT" in result.stderr, result.stderr

# A line larger than the memory limit fails at the limit and returns no partial line.
result = run(echo, b"x" * (24 * 1024 * 1024) + b"\n", "--memory-limit-mib", "16")
assert result.returncode != 0 and result.stdout == b"", (result.returncode, result.stdout[:80])
assert b"LANA_ERR_OOM" in result.stderr or b"LANA_ERR_LIMIT" in result.stderr, result.stderr

# Wrong arity is a compile-time or runtime error, never a read.
result = run(program("arity.lana", 'print(read_line("x"));\n'), b"ignored\n")
assert result.returncode != 0 and result.stdout == b"", result

# The bridge worker's stdin carries its protocol, so read_line is refused there.
source = program("bridge.lana", "let line = read_line();\nprint(line);\n")
worker = subprocess.run([CLI, "bridge-worker"], capture_output=True, timeout=120,
                        input=(json.dumps({"schema": 1, "op": "run", "path": source, "input": None}) + "\n").encode())
assert b"LANA_ERR_UNSUPPORTED_OPERATION" in worker.stdout, worker

# The worker loop: one request line in, one reply line out, over pipes, for many rounds.
# Each reply must arrive before the next request is written, so nothing may sit in a buffer.
worker_source = program("worker.lana", """let line = read_line();
while (line != null) {
    let parsed = json_parse(line);
    assert(result_is_ok(parsed), "invalid request");
    let reply = map_new();
    reply["echo"] = result_value(parsed);
    print(json_stringify(reply));
    line = read_line();
}
print("WORKER_END");
""")
process = subprocess.Popen([CLI, "run", worker_source], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE)
try:
    for round in range(150):
        request = {"round": round, "text": "héllo ☃"}
        process.stdin.write((json.dumps(request) + "\n").encode())
        process.stdin.flush()
        reply = process.stdout.readline()
        assert reply.endswith(b"\n"), (round, reply)
        assert json.loads(reply) == {"echo": request}, (round, reply)
    process.stdin.close()
    assert process.stdout.readline() == b"WORKER_END\n"
    assert process.wait(timeout=60) == 0, process.stderr.read()
finally:
    process.kill()

print("READ_LINE_PASS")
