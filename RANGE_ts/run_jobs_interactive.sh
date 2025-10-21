#!/bin/bash

f=$1

mkdir -p task-001-t1x-f$f-h32-n1
mkdir -p task-002-t1x-f$f-h32-n2
mkdir -p task-003-t1x-f$f-h32-n3
mkdir -p task-004-t1x-f$f-h64-n1
mkdir -p task-005-t1x-f$f-h64-n2
mkdir -p task-006-t1x-f$f-h64-n3
mkdir -p task-007-t1x-f$f-h128-n1
mkdir -p task-008-t1x-f$f-h128-n2
mkdir -p task-009-t1x-f$f-h128-n3

mkdir -p task-011-t1x-f$f-h16-n1
mkdir -p task-012-t1x-f$f-h16-n2
mkdir -p task-013-t1x-f$f-h16-n3
mkdir -p task-014-t1x-f$f-h8-n1
mkdir -p task-015-t1x-f$f-h8-n2
mkdir -p task-016-t1x-f$f-h8-n3


cd task-001-t1x-f$f-h32-n1 ; python ../../driver_fitting_EGNN.py --feature $f --hidden 32 --nlayer 1 ; cd ../;
cd task-002-t1x-f$f-h32-n2 ; python ../../driver_fitting_EGNN.py --feature $f --hidden 32 --nlayer 2 ; cd ../;
cd task-003-t1x-f$f-h32-n3 ; python ../../driver_fitting_EGNN.py --feature $f --hidden 32 --nlayer 3 ; cd ../;
cd task-004-t1x-f$f-h64-n1 ; python ../../driver_fitting_EGNN.py --feature $f --hidden 64 --nlayer 1 ; cd ../;
cd task-005-t1x-f$f-h64-n2 ; python ../../driver_fitting_EGNN.py --feature $f --hidden 64 --nlayer 2 ; cd ../;
cd task-006-t1x-f$f-h64-n3 ; python ../../driver_fitting_EGNN.py --feature $f --hidden 64 --nlayer 3 ; cd ../;
cd task-007-t1x-f$f-h128-n1; python ../../driver_fitting_EGNN.py --feature $f --hidden 128 --nlayer 1 ; cd ../;
cd task-008-t1x-f$f-h128-n2; python ../../driver_fitting_EGNN.py --feature $f --hidden 128 --nlayer 2 ; cd ../;
cd task-009-t1x-f$f-h128-n3; python ../../driver_fitting_EGNN.py --feature $f --hidden 128 --nlayer 3 ; cd ../;
                                                                             
cd task-011-t1x-f$f-h16-n1 ; python ../../driver_fitting_EGNN.py --feature $f --hidden 16 --nlayer 1 ; cd ../;
cd task-012-t1x-f$f-h16-n2 ; python ../../driver_fitting_EGNN.py --feature $f --hidden 16 --nlayer 2 ; cd ../;
cd task-013-t1x-f$f-h16-n3 ; python ../../driver_fitting_EGNN.py --feature $f --hidden 16 --nlayer 3 ; cd ../;
cd task-014-t1x-f$f-h8-n1  ; python ../../driver_fitting_EGNN.py --feature $f --hidden 8  --nlayer 1 ; cd ../;
cd task-015-t1x-f$f-h8-n2  ; python ../../driver_fitting_EGNN.py --feature $f --hidden 8  --nlayer 2 ; cd ../;
cd task-016-t1x-f$f-h8-n3  ; python ../../driver_fitting_EGNN.py --feature $f --hidden 8  --nlayer 3 ; cd ../;

