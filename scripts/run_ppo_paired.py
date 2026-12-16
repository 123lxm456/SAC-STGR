"""Three PPO trainings (300 x 1000 decisions) and same-seed frozen 1500-step tests.

Uses the audited paired scheduler; never schedules M1 or w/o risk predictor.
"""
import sys

from run_m1_s0_paired import main


if __name__ == '__main__':
    sys.exit(main(profile='ppo-paired-v1', protocol_name='ppo_paired.json'))
