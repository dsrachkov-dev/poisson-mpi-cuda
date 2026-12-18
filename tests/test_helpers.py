#!/usr/bin/env python3
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0,str(ROOT/"scripts"))
from pin_rank import select_cpus
from prepare_jobs import make_job
from package import FILES


class Helpers(unittest.TestCase):
    def test_cpu_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            for cpu in range(8):
                path = base/"cpu{}".format(cpu)/"topology"
                path.mkdir(parents=True)
                (path/"core_id").write_text(str((cpu//2)%2))
                (path/"physical_package_id").write_text(str(cpu//4))
            self.assertEqual(select_cpus(range(8),4,base=base),[0,2,4,6])
            self.assertEqual(select_cpus(range(8),8,2,base),list(range(8)))
            self.assertEqual(select_cpus({3,5,7},3,base=base),[3,5,7])
            with self.assertRaises(ValueError):
                select_cpus(range(8),5,base=base)
            with self.assertRaises(ValueError):
                select_cpus(range(8),0,base=base)

    def test_cases(self):
        with (ROOT/"scripts/cases.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        cases = {(r["suite"],r["mode"],int(r["m"]),int(r["n"]),int(r["processes"]),int(r["threads"])) for r in rows}
        expected = set()
        for size in (20,40,80):
            expected.add(("main","seq",size,size,1,1))
        for t in (1,4,16):
            expected.add(("main","omp",80,80,1,t))
        for p in (1,2,4):
            expected.add(("main","mpi",80,80,p,1))
        for p in (1,2):
            expected.add(("main","hybrid",80,80,p,4))
        for m,n,counts,processes in ((400,600,(2,4,8,16),2),(800,1200,(4,8,16,32),4)):
            expected.add(("appendix","seq",m,n,1,1))
            for count in counts:
                expected.add(("appendix","omp",m,n,1,count))
                expected.add(("appendix","mpi",m,n,count,1))
            for t in (1,2,4,8):
                expected.add(("appendix","hybrid",m,n,processes,t))
        self.assertEqual(cases,expected)
        self.assertEqual(len(cases),len(rows))
        for row in rows:
            name, text = make_job(row)
            checked = subprocess.run(["bash","-n"],input=text,universal_newlines=True,
                                     stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            self.assertEqual(checked.returncode,0,checked.stderr)
            if name=="omp-800x1200-p1-t32":
                self.assertIn("#BSUB -n 16",text)
                self.assertIn("--threads-per-core 2",text)
            if name in ("mpi-800x1200-p32-t1","hybrid-800x1200-p4-t8"):
                self.assertIn("#BSUB -n 32",text)
                self.assertIn("span[ptile=16]",text)

    def test_package(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"source.tar.gz"
            subprocess.run([sys.executable,str(ROOT/"scripts/package.py"),"--out",str(path)],
                           check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            with tarfile.open(str(path)) as archive:
                self.assertEqual(set(archive.getnames()),{"poisson-v7/"+n for n in FILES}|{"poisson-v7/SHA256SUMS"})
                manifest = archive.extractfile("poisson-v7/SHA256SUMS").read().decode()
                for line in manifest.splitlines():
                    digest,name = line.split("  ",1)
                    data = archive.extractfile("poisson-v7/"+name).read()
                    self.assertEqual(hashlib.sha256(data).hexdigest(),digest)
                    self.assertEqual(data,(ROOT/name).read_bytes())
                for entry in archive.getmembers():
                    self.assertTrue(entry.isfile())
                    self.assertEqual(entry.uid,0)
                    self.assertEqual(entry.uname,"")
                    self.assertFalse(entry.pax_headers)


if __name__=="__main__":
    unittest.main()
