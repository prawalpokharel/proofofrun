#!/bin/bash
# Starts a SLURM cluster of one node in a container, and runs jobs.py on it.
#
#   docker build -t proofofrun-slurm tests/slurm
#   docker run --rm --init --hostname node1 -v "$PWD:/src:ro" --cgroupns private \
#     --cap-add SYS_ADMIN --security-opt apparmor=unconfined \
#     proofofrun-slurm bash /src/tests/slurm/run.sh cgroup
#
# The argument is how SLURM finds the processes of a job: cgroup, linuxproc or pgid. They
# differ in how a signal is sent. cgroup signals the processes that SLURM started itself, and
# not the ones below them. linuxproc signals all of them one by one, and pgid signals the
# process group. SIGKILL goes to all of them. Only cgroup needs the options of the second line.
set -eu
track="$1"

mkdir -p /run/munge /etc/slurm /var/log/slurm /var/spool/slurmctld /var/spool/slurmd
chown munge: /run/munge
chown slurm: /var/log/slurm /var/spool/slurmctld

# With config_overrides the node can have more CPUs than the computer, so that all of the
# jobs run at the same time. Most of them only wait.
cat > /etc/slurm/slurm.conf <<CONF
ClusterName=test
SlurmctldHost=$(hostname -s)
SlurmUser=slurm
AuthType=auth/munge
CredType=cred/munge
MpiDefault=none
ProctrackType=proctrack/$track
TaskPlugin=task/none
JobAcctGatherType=jobacct_gather/none
SelectType=select/cons_tres
SelectTypeParameters=CR_CPU
KillWait=30
StateSaveLocation=/var/spool/slurmctld
SlurmdSpoolDir=/var/spool/slurmd
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
SlurmdDebug=debug
SlurmdParameters=config_overrides
NodeName=$(hostname -s) CPUs=24 State=UNKNOWN
PartitionName=main Nodes=ALL Default=YES MaxTime=INFINITE State=UP
CONF

if [ "$track" = cgroup ]; then
    printf 'CgroupPlugin=cgroup/v2\nIgnoreSystemd=yes\n' > /etc/slurm/cgroup.conf
    # A cgroup that has processes of its own cannot hand controllers on to the ones below it,
    # so process 1 and this script leave the first one.
    mount -o remount,rw /sys/fs/cgroup
    mkdir /sys/fs/cgroup/script /sys/fs/cgroup/slurmd
    echo 1 > /sys/fs/cgroup/script/cgroup.procs
    echo $$ > /sys/fs/cgroup/script/cgroup.procs
    echo '+cpuset +cpu +memory +pids' > /sys/fs/cgroup/cgroup.subtree_control
else
    echo 'CgroupPlugin=disabled' > /etc/slurm/cgroup.conf
fi

runuser -u munge -- munged
slurmctld
(
    # slurmd empties the cgroup it starts in, and gives up if one of the processes there ends
    # meanwhile. So it gets a cgroup to itself.
    [ "$track" != cgroup ] || echo "$BASHPID" > /sys/fs/cgroup/slurmd/cgroup.procs
    exec slurmd
)
SECONDS=0
until [ "$(sinfo -h -o %t 2> /dev/null)" = idle ]; do
    if [ "$SECONDS" -gt 300 ]; then
        echo "the node did not start. The end of the log of slurmd:"
        tail -n 30 /var/log/slurm/slurmd.log
        exit 1
    fi
    sleep 0.5
done
echo "$(sbatch --version), $(uname -srm), $(scontrol show config | grep ProctrackType | tr -s ' '), node $(sinfo -h -o %t)"

cp -r /src /tmp/source # pip writes into the folder it builds
python3 -m pip install --quiet --root-user-action=ignore --disable-pip-version-check /tmp/source
status=0
runuser -u tester -- env HOME=/home/tester python3 /src/tests/slurm/jobs.py /home/tester/jobs || status=$?
if [ "$status" != 0 ]; then
    grep -E 'Sending signal|exited' /var/log/slurm/slurmd.log | tail -n 200
fi
exit "$status"
