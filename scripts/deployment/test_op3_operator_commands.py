"""Exercise the six operator routes without starting the camera or robot."""
import os
from pathlib import Path
import shlex
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[2]


class OperatorCommandsTest(unittest.TestCase):
    def dry_run(self, *args, display=':99'):
        env = os.environ.copy()
        if display is None:
            env.pop('DISPLAY', None)
        else:
            env['DISPLAY'] = display
        result = subprocess.run(['bash', 'scripts/run_op3.sh', *args, '--dry-run'],
                                cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        return [shlex.split(line.removeprefix('Command: ')) for line in result.stdout.splitlines()
                if line.startswith('Command: ')]

    def test_six_requested_routes(self):
        for condition in ('diam', 'berjalan'):
            for model in ('qat', 'fp32'):
                with self.subTest(condition=condition, model=model):
                    commands = self.dry_run('--model', model, '--action', 'ros', '--condition', condition)
                    self.assertEqual(len(commands), 1)
                    command = commands[0]
                    self.assertIn('--preview', command)
                    self.assertEqual(command[command.index('--runs') + 1], '3')
                    self.assertEqual(command[command.index('--seconds') + 1], '60')
                    self.assertEqual(command[command.index('--image-qos-reliability') + 1], 'reliable')
                    self.assertEqual(command[command.index('--image-qos-depth') + 1], '1')
                    self.assertEqual(command[command.index('--condition') + 1], condition)
            commands = self.dry_run('--model', 'non_openvino', '--action', 'camera',
                                    '--condition', condition, '--runs', '3')
            self.assertEqual(len(commands), 3)
            outputs = []
            for command in commands:
                self.assertIn('scripts/deployment/benchmark_op3_pytorch.py', command)
                self.assertIn('--show', command)
                self.assertEqual(command[command.index('--experiment-condition') + 1], condition)
                self.assertEqual(command[command.index('--seconds') + 1], '60')
                outputs.append(command[command.index('--output-dir') + 1])
            self.assertEqual(len(set(outputs)), 3)

    def test_preview_can_be_disabled(self):
        command = self.dry_run('--model', 'qat', '--action', 'ros', '--no-preview')[0]
        self.assertNotIn('--preview', command)
        command = self.dry_run('--model', 'qat', '--action', 'ros', display=None)[0]
        self.assertNotIn('--preview', command)


if __name__ == '__main__':
    unittest.main()
