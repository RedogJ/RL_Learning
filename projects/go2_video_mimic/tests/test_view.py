"""Viewer CLI/asset/launcher checks that do not require Docker or a GPU."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from go2_video_mimic.view import arguments, validate_assets


class ViewerInputTests(unittest.TestCase):
    def test_defaults_and_headless_arguments(self):
        args = arguments(['--checkpoint', 'model.pt'])
        self.assertEqual(args.speed, 1.)
        self.assertEqual(args.steps, 0)
        self.assertEqual(args.reset_delay, 3.)
        self.assertFalse(args.headless)
        args = arguments(['--checkpoint', 'model.pt', '--headless', '--steps', '10'])
        self.assertTrue(args.headless)
        self.assertEqual(args.steps, 10)

    def test_invalid_arguments(self):
        cases = [[], ['--speed', '0'], ['--speed', 'nan'], ['--speed', '-1'],
                 ['--ghost-offset-y', 'inf'], ['--headless'], ['--steps', '-1'],
                 ['--reset-delay', '-1'], ['--reset-delay', 'nan'], ['--reset-delay', 'inf']]
        for extra in cases:
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    arguments([] if not extra else ['--checkpoint', 'model.pt', *extra])

    def test_reference_and_robot_hashes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            motion, robot = root/'motion.npy', root/'go2.xml'
            motion.write_bytes(b'test reference')
            robot.write_text('<mujoco/>')
            metadata = {'fps': 50., 'frames': 92, 'duration_s': 1.82}
            motion.with_name('clip.json').write_text(json.dumps(metadata))
            checkpoint = dict(motion_sha256=hashlib.sha256(motion.read_bytes()).hexdigest(),
                              robot_sha256=hashlib.sha256(robot.read_bytes()).hexdigest())
            self.assertEqual(validate_assets(checkpoint, motion, robot), metadata)
            for path in (motion, robot):
                saved = path.read_bytes()
                path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    validate_assets(checkpoint, motion, robot)
                path.write_bytes(saved)


class ViewerLauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='video-view-test-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/'repo with spaces'
        self.project = self.root/'projects/go2_video_mimic'
        self.project.mkdir(parents=True)
        source = Path(__file__).resolve().parents[1]/'run.sh'
        self.launcher = self.project/'run.sh'
        shutil.copy2(source, self.launcher)
        shutil.copy2(source.with_name('run_view.sh'), self.project/'run_view.sh')
        self.bin = Path(self.tmp.name)/'bin'
        self.bin.mkdir()
        self.log = Path(self.tmp.name)/'docker.jsonl'
        self._program('docker', '''import json, os, sys
args = sys.argv[1:]
with open(os.environ['MOCK_DOCKER_LOG'], 'a') as f: f.write(json.dumps(args)+'\\n')
if args[0] == 'info': sys.exit(int(os.environ.get('MOCK_INFO_EXIT', '0')))
if args[0] == 'run' and args[-1] == 'command -v ffmpeg':
 print('/usr/bin/ffmpeg'); sys.exit(0)
if args[0] == 'run': sys.exit(int(os.environ.get('MOCK_RUN_EXIT', '0')))
''')
        self._program('xauth', '''import pathlib, sys
if sys.argv[1] == 'nlist': print('0100 mock-cookie')
elif sys.argv[1] == '-f':
 sys.stdin.read(); pathlib.Path(sys.argv[2]).write_bytes(b'mock cookie')
''')
        self._program('sudo', '''import os, sys
os.execvp(sys.argv[1], sys.argv[1:])
''')
        self.env = dict(os.environ, PATH=str(self.bin)+os.pathsep+os.environ['PATH'],
                        MOCK_DOCKER_LOG=str(self.log), DISPLAY=':99',
                        VIDEO_MIMIC_VIEW_CACHE=str(Path(self.tmp.name)/'view cache'))
        for name in ('VIDEO_FFMPEG', 'VIDEO_FFMPEG_CONTAINER', 'SUPERMIMIC_IMAGE',
                     'SUPERMIMIC_PYTHON'):
            self.env.pop(name, None)

    def _program(self, name, source):
        path = self.bin/name
        path.write_text('#!/usr/bin/python3\n'+source)
        path.chmod(0o755)

    def run_launcher(self, *args, **env):
        return subprocess.run(['bash', str(self.launcher), *args], cwd=self.root,
                              env=dict(self.env, **env), capture_output=True, text=True)

    def calls(self):
        return [json.loads(row) for row in self.log.read_text().splitlines()]

    def test_headless_launch_maps_checkpoint_and_does_not_require_display(self):
        result = self.run_launcher('view', '--checkpoint', 'projects/go2_video_mimic/model.pt',
                                   '--headless', '--steps', '2', DISPLAY='')
        self.assertEqual(result.returncode, 0, result.stderr)
        command = self.calls()[-1]
        self.assertIn('go2_video_mimic.view', command)
        self.assertIn('/workspace/projects/go2_video_mimic/model.pt', command)
        self.assertIn('--gpus', command)
        self.assertIn('MUJOCO_GL=egl', command)
        self.assertNotIn('MUJOCO_GL=glfw', command)
        self.assertFalse((self.project/'logs').exists())
        self.assertTrue((Path(self.env['VIDEO_MIMIC_VIEW_CACHE'])/'warp').is_dir())

    def test_window_launch_uses_cookie_and_cleans_it_even_on_failure(self):
        for status in ('0', '17'):
            with self.subTest(status=status):
                result = self.run_launcher('view', '--checkpoint', '/workspace/model.pt',
                                           MOCK_RUN_EXIT=status)
                self.assertEqual(result.returncode, int(status), result.stderr)
                command = self.calls()[-1]
                self.assertIn('MUJOCO_GL=glfw', command)
                self.assertIn('DISPLAY=:99', command)
                mount = next(x for x in command if 'target=/tmp/video-mimic.xauth' in x)
                cookie = mount.split('source=', 1)[1].split(',target=', 1)[0]
                self.assertFalse(Path(cookie).exists(), 'X11 cookie leaked after exit')

    def test_window_requires_display(self):
        result = self.run_launcher('view', '--checkpoint', '/workspace/model.pt', DISPLAY='')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('desktop terminal', result.stderr)
        self.assertFalse(any(c[0] == 'run' for c in self.calls()))

    def test_sudo_fallback(self):
        result = self.run_launcher('view', '--checkpoint', '/workspace/model.pt',
                                   '--headless', '--steps', '1', MOCK_INFO_EXIT='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('go2_video_mimic.view', self.calls()[-1])

    def test_play_opens_window_using_viewer(self):
        result = self.run_launcher('play', '--checkpoint', '/workspace/model.pt')
        self.assertEqual(result.returncode, 0, result.stderr)
        command = self.calls()[-1]
        self.assertIn('go2_video_mimic.view', command)
        self.assertIn('MUJOCO_GL=glfw', command)
        self.assertIn('PYGLFW_LIBRARY_VARIANT=x11', command)
        self.assertNotIn('go2_video_mimic.evaluate', command)

    def test_evaluate_keeps_mp4_entrypoint(self):
        result = self.run_launcher('evaluate', '--checkpoint', '/workspace/model.pt',
                                   '--video', 'projects/go2_video_mimic/videos/test.mp4')
        self.assertEqual(result.returncode, 0, result.stderr)
        command = self.calls()[-1]
        self.assertIn('go2_video_mimic.evaluate', command)
        self.assertIn('VIDEO_FFMPEG=/usr/bin/ffmpeg', command)
        self.assertNotIn('MUJOCO_GL=glfw', command)


if __name__ == '__main__':
    unittest.main()
