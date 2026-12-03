    ! Analytic QM provider for the two singlet states of Tully model 2.
    block
      real*8 :: x, v, w, dv, dw, gap, dgap
      if (ctrl%natom/=1.or.ctrl%nstates/=2.or.ctrl%calc_second/=0) error stop 'Invalid Tully input'
      x = traj%geom_ad(1,1)
      v = 0.05d0 - 0.1d0*exp(-0.28d0*x*x)
      w = 0.015d0*exp(-0.06d0*x*x)
      dv = 0.056d0*x*exp(-0.28d0*x*x)
      dw = -0.12d0*x*w
      gap = hypot(v,2*w)
      dgap = (v*dv+4*w*dw)/gap
      traj%H_MCH_ss = 0
      traj%H_MCH_ss(1,1) = (v-gap)/2
      traj%H_MCH_ss(2,2) = (v+gap)/2
      traj%grad_MCH_sad = 0
      traj%grad_MCH_sad(:,1,1) = [(dv-dgap)/2,(dv+dgap)/2]
      traj%NACdr_ssad = 0
      traj%NACdr_ssad(1,2,1,1) = (v*dw-w*dv)/gap**2
      traj%NACdr_ssad(2,1,1,1) = -traj%NACdr_ssad(1,2,1,1)
      traj%DM_ssd = 0
      traj%phases_found = .true.
      traj%phases_s = 1
      if (traj%step==0) traj%phases_old_s = 1
    end block
