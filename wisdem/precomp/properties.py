import wisdem.commonse.cnumpy as np

eps = 1e-10

def properties(chord, tw_aero_d, tw_prime_d, le_loc, xnode, ynode, e1, e2, g12, anu12, density, xsec_nodeU, n_laminaU, n_pliesU, t_lamU, tht_lamU, mat_lamU, xsec_nodeL, n_laminaL, n_pliesL, t_lamL, tht_lamL, mat_lamL, nweb, loc_web, n_laminaW, n_pliesW, t_lamW, tht_lamW, mat_lamW):

    chord = np.array(chord)
    tw_aero_d = np.array(tw_aero_d)
    tw_prime_d = np.array(tw_prime_d)
    le_loc = np.array(le_loc)
    xnode = np.array(xnode)
    ynode = np.array(ynode)
    e1 = np.array(e1)
    e2 = np.array(e2)
    g12 = np.array(g12)
    anu12 = np.array(anu12)
    density = np.array(density)
    xsec_nodeU = np.array(xsec_nodeU)
    t_lamU = np.array(t_lamU)
    tht_lamU = np.array(tht_lamU)
    xsec_nodeL = np.array(xsec_nodeL)
    t_lamL = np.array(t_lamL)
    tht_lamL = np.array(tht_lamL)
    loc_web = np.array(loc_web)
    t_lamW = np.array(t_lamW)
    tht_lamW = np.array(tht_lamW)
    
    n_laminaU = np.array(n_laminaU, dtype=np.int_)
    n_pliesU = np.array(n_pliesU, dtype=np.int_)
    mat_lamU = np.array(mat_lamU, dtype=np.int_)
    n_laminaL = np.array(n_laminaL, dtype=np.int_)
    n_pliesL = np.array(n_pliesL, dtype=np.int_)
    mat_lamL = np.array(mat_lamL, dtype=np.int_)
    n_laminaW = np.array(n_laminaW, dtype=np.int_)
    n_pliesW = np.array(n_pliesW, dtype=np.int_)
    mat_lamW = np.array(mat_lamW, dtype=np.int_)

    max_sectors = np.int_(np.max([n_laminaU.size, n_laminaL.size, n_laminaW.size]))
    max_laminatesUL = np.int_(np.max([n_laminaU.max(), n_laminaL.max()]))
    max_laminatesW = np.int_(np.max(n_laminaW.max()))

    n_materials = len(e1)
    n_af_nodes = len(xnode)
    n_sctU = len(n_laminaU)
    n_sctL = len(n_laminaL)
    
    r2d = 180.0 / np.pi

    webs_exist = nweb > 0

    if le_loc < 0.0:
        print(' WARNING** leading edge aft of reference axis **')

    if np.any(anu12 > np.sqrt(e1/e2)):
        idx = np.where(anu12 > np.sqrt(e1/e2))[0]
        raise ValueError(f'**ERROR** material {idx+1} properties not consistent')

    if n_af_nodes <= 2:
        raise ValueError(' ERROR** min 3 nodes reqd to define airfoil geom')

    location = np.argmin(xnode)
    if location != 0:
        raise ValueError(' ERROR** the first airfoil node not a leading node')

    if np.abs(xnode[0]) > eps or np.abs(ynode[0]) > eps:
        raise ValueError(' ERROR** leading-edge node not located at (0,0)')

    location = np.argmax(xnode)
    if xnode.max() > 1.0:
        raise ValueError(' ERROR** trailing-edge node exceeds chord boundary')

    tenode_u = location
    ncounter = np.where(np.abs(xnode[location:] - xnode[location]) < eps)[0].max()

    tenode_l = tenode_u + ncounter
    nodes_u = xnode[:(tenode_u+1)].size
    nodes_l = xnode[tenode_l:].size

    xnode_u = xnode[:nodes_u]
    ynode_u = ynode[:nodes_u]
    xnode_l = np.r_[xnode[0], np.flipud(xnode[tenode_l:])]
    ynode_l = np.r_[ynode[0], np.flipud(ynode[tenode_l:])]

    if np.any(np.abs(np.diff(xnode_u) <= eps)):
        raise ValueError(' ERROR** upper surface not single-valued')

    if np.any(np.abs(np.diff(xnode_l) <= eps)):
        raise ValueError(' ERROR** lower surface not single-valued')

    if ynode_u[1]/xnode_u[1] <= ynode_l[1]/xnode_l[1]:
        raise ValueError(' ERROR** airfoil node numbering not clockwise')

    yinterp_lu = np.interp(xnode_l, xnode_u, ynode_u)
    if np.any(ynode_l[1:-1] >= yinterp_lu[1:-1]):
        raise ValueError(' ERROR** airfoil shape self-crossing')

    if webs_exist:
        # Vectorize the embed
        weby_u = np.interp(loc_web, xnode_u, ynode_u)
        weby_l = np.interp(loc_web, xnode_l, ynode_l)
        xnode_u, idx = np.unique(np.r_[xnode_u, loc_web], return_index=True)
        ynode_u = (np.r_[ynode_u, weby_u])[idx]
        xnode_l, idx = np.unique(np.r_[xnode_l, loc_web], return_index=True)
        ynode_l = (np.r_[ynode_l, weby_l])[idx]
    else:
        weby_u = weby_l = np.array([])

    n_scts = np.array([n_sctU, n_sctL])
    xsec_node = np.zeros((2, max_sectors+1))
    xsec_node[0,:xsec_nodeU.size] = xsec_nodeU
    xsec_node[1,:xsec_nodeL.size] = xsec_nodeL
    if np.any(n_scts <= 0):
        raise ValueError(' ERROR** no of sectors not positive')
    if np.any(xsec_node[:, 0] < 0.0):
        raise ValueError(' ERROR** sector node x-location not positive')
    if np.any(np.diff(xsec_nodeU) <= 0.0):
        raise ValueError(' ERROR** upper sector nodal x-locations not in ascending order')
    if np.any(np.diff(xsec_nodeL) <= 0.0):
        raise ValueError(' ERROR** lower sector nodal x-locations not in ascending order')

    n_weblams = n_laminaW    
    n_laminas = np.zeros((2, max_sectors), dtype=np.int_)
    n_laminas[0,:n_laminaU.size] = n_laminaU
    n_laminas[1,:n_laminaL.size] = n_laminaL
    
    tht_lam = np.zeros((2, max_sectors, max_laminatesUL))
    tlam = np.zeros((2, max_sectors, max_laminatesUL))
    mat_id = np.zeros((2, max_sectors, max_laminatesUL), dtype=np.int_)
    wmat_id = np.zeros((nweb, max_laminatesW), dtype=np.int_)
    tht_wlam = np.zeros((nweb, max_laminatesW))
    twlam = np.zeros((nweb, max_laminatesW))

    k = 0
    for i in range(n_sctU):
        for j in range(n_laminaU[i]):
            tlam[0, i, j] = n_pliesU[k] * t_lamU[k]
            tht_lam[0, i, j] = tht_lamU[k] / r2d
            mat_id[0, i, j] = mat_lamU[k] - 1 # Input is 1-based indexing for Fortran
            k += 1

    k = 0
    for i in range(n_sctL):
        for j in range(n_laminaL[i]):
            tlam[1, i, j] = n_pliesL[k] * t_lamL[k]
            tht_lam[1, i, j] = tht_lamL[k] / r2d
            mat_id[1, i, j] = mat_lamL[k] - 1 # Input is 1-based indexing for Fortran
            k += 1

    k = 0
    for i in range(nweb):
        for j in range(n_laminaW[i]):
            twlam[i, j] = n_pliesW[k] * t_lamW[k]
            tht_wlam[i, j] = tht_lamW[k] / r2d
            wmat_id[i, j] = mat_lamW[k] - 1 # Input is 1-based indexing for Fortran
            k += 1

    xu1 = xsec_node[0, 0]
    xu2 = xsec_node[0, n_sctU]
    if xu2 > xnode_u[-1]:
        raise ValueError(f' ERROR** upper-surf last sector node out of bounds {xu2} {xnode_u[-1]}')
    xl1 = xsec_node[1, 0]
    xl2 = xsec_node[1, n_sctL]
    if xl2 > xnode_l[-1]:
        raise ValueError(f' ERROR** lower-surf last sector node out of bounds {xl2} {xnode_l[-1]}')
            
    # Vectorize the embed
    yinterp_u = np.interp(xsec_nodeU, xnode_u, ynode_u)
    xnode_u, idx = np.unique(np.r_[xnode_u, xsec_nodeU], return_index=True)
    ynode_u = (np.r_[ynode_u, yinterp_u])[idx]
    yu1 = yinterp_u[0]
    yu2 = yinterp_u[-1]
    ndu1 = np.searchsorted(xnode_u, xu1)
    ndu2 = np.searchsorted(xnode_u, xu2)

    yinterp_l = np.interp(xsec_nodeL, xnode_l, ynode_l)
    xnode_l, idx = np.unique(np.r_[xnode_l, xsec_nodeL], return_index=True)
    ynode_l = (np.r_[ynode_l, yinterp_l])[idx]
    yl1 = yinterp_l[0]
    yl2 = yinterp_l[-1]
    ndl1 = np.searchsorted(xnode_l, xl1)
    ndl2 = np.searchsorted(xnode_l, xl2)

    nseg_u = ndu2 - ndu1
    nseg_l = ndl2 - ndl1
    nseg_p = nseg_u + nseg_l
    nseg = nseg_p + nweb if webs_exist else nseg_p
    
    if np.abs(xu1 - xl1) > eps:
        print(' WARNING** the leading edge may be open; check closure')
    else:
        if (yu1 - yl1) > eps:
            wreq = 1
            if webs_exist:
                if np.abs(xu1 - loc_web[0]) < eps:
                    wreq = 0
            if wreq == 1:
                print(' WARNING** open leading edge; check web requirement')

    if np.abs(xu2 - xl2) > eps:
        print(' WARNING** the trailing edge may be open; check closure')
    else:
        if (yu2 - yl2) > eps:
            wreq = 1
            if webs_exist:
                if np.abs(xu2 - loc_web[-1]) < eps:
                    wreq = 0
            if wreq == 1:
                print(' WARNING** open trailing edge; check web requirement')

    if webs_exist:
        if loc_web[0] < xu1 or loc_web[0] < xl1:
            print('ERROR** first web out of sectors-bounded airfoil')
        if loc_web[-1] > xu2 or loc_web[-1] > xl2:
            print(' ERROR** last web out of sectors-bounded airfoil')

    # Begin segment calculations
    tw_aero = tw_aero_d / r2d
    tw_prime = tw_prime_d / r2d
    tphip = tw_prime

    anud = 1.0 - anu12 * anu12 * e2 / e1
    q11 = e1 / anud
    q22 = e2 / anud
    q12 = anu12 * e2 / anud
    q66 = g12

    isur, idsect, yseg, zseg, wseg, sthseg, cthseg, s2thseg, c2thseg = seg_info(chord, le_loc, nseg, nseg_u, nseg_p, xnode_u, ynode_u, xnode_l, ynode_l, ndl1, ndu1, loc_web, weby_u, weby_l, n_scts, xsec_node)

    def reduced_stiffness(t, thp, mat):
        """Stiffness times thickness of all plies, for laminates without hoop stress"""
        qtil = q_tildas(*q_bars(thp, q11[mat], q22[mat], q12[mat], q66[mat]))
        return qtil[0] * t, qtil[1] * t, qtil[2] * t

    def middle(t):
        """Distance of the middle of the plies from the outer surface"""
        return np.cumsum(t, axis=-1) - 0.5 * t

    # Arrays of shape (segments, plies); missing plies have no thickness.  First the shell segments
    ks, idsec = isur[:nseg_p], idsect[:nseg_p]
    ysg, zsg, w, sths, cths = (x[:nseg_p, np.newaxis] for x in (yseg, zseg, wseg, sthseg, cthseg))
    inward = np.where(ks == 0, -1.0, 1.0)[:, np.newaxis]
    t = tlam[ks, idsec, :]
    tbar = middle(tlam)[ks, idsec, :]
    qt11, qt12, qt22 = (q[ks, idsec, :] for q in reduced_stiffness(tlam, tht_lam, mat_id))
    y_ply = ysg - inward * tbar * sths
    z_ply = zsg + inward * tbar * cths

    # get section sc
    sigma = np.sum(w * np.abs(zsg + inward * 0.5 * np.sum(t, axis=1, keepdims=True) * cths) * cths)
    ea_shell = np.sum(w * qt11)
    y_sc = np.sum(w * qt11 * y_ply) / ea_shell
    z_sc = np.sum(w * qt11 * z_ply) / ea_shell
    #---------------- end section sc -----------

    # section properties: all plies of shell and webs, with respect to the shear center
    y0, z0 = y_ply - y_sc, z_ply - z_sc

    q2bar = np.sum(qt22, axis=1)
    wdq2bar = w[:, 0] / q2bar
    ap = np.sum(wdq2bar)
    bp = np.sum(wdq2bar * np.sum(qt12, axis=1))
    cp = np.sum(wdq2bar * np.sum(qt12 * (y0**2 + z0**2) * tphip * t, axis=1))
    dp = np.sum(wdq2bar * np.sum(z0 * qt12, axis=1))
    ep = np.sum(wdq2bar * np.sum(y0 * qt12, axis=1))

    plies = [(w, t, y0, z0, qt11, density[mat_id[ks, idsec, :]] * t, slice(0, nseg_p))]
    if webs_exist:
        iweb = idsect[nseg_p:]
        t = twlam[iweb, :]
        ones = np.ones(t.shape)
        plies.append(
            (
                wseg[nseg_p:, np.newaxis],
                t,
                yseg[nseg_p:, np.newaxis] - middle(t) / 2.0 - y_sc,
                zseg[nseg_p:, np.newaxis] * ones - z_sc,
                reduced_stiffness(twlam, tht_wlam, wmat_id)[0][iweb, :],
                density[wmat_id[iweb, :]] * t,
                slice(nseg_p, nseg),
            )
        )

    eabar = q11ya = q11za = q11ysqa = q11zsqa = q11yza = 0.0
    mass = rhoya = rhoza = rhoysqa = rhozsqa = rhoyza = 0.0
    for w, t, y0, z0, qt11, rot, at in plies:
        ieta1 = (t ** 2) / 12.0
        izeta1 = (w ** 2) / 12.0
        iepz = 0.5 * (ieta1 + izeta1)
        iemz = 0.5 * (ieta1 - izeta1)
        ipp = iepz + iemz * c2thseg[at, np.newaxis]
        iqq = iepz - iemz * c2thseg[at, np.newaxis]
        ipq = iemz * s2thseg[at, np.newaxis]
        yy, zz, yz = y0 * y0 + iqq, z0 * z0 + ipp, y0 * z0 + ipq

        ea = qt11 * w
        eabar = eabar + np.sum(ea)
        q11ya = q11ya + np.sum(ea * y0)
        q11za = q11za + np.sum(ea * z0)
        q11ysqa = q11ysqa + np.sum(ea * yy)
        q11zsqa = q11zsqa + np.sum(ea * zz)
        q11yza = q11yza + np.sum(ea * yz)

        rhoa = rot * w
        mass = mass + np.sum(rhoa)
        rhoya = rhoya + np.sum(rhoa * y0)
        rhoza = rhoza + np.sum(rhoa * z0)
        rhoysqa = rhoysqa + np.sum(rhoa * yy)
        rhozsqa = rhozsqa + np.sum(rhoa * zz)
        rhoyza = rhoyza + np.sum(rhoa * yz)
    area = np.sum(wseg)

    y_tc = q11ya / eabar
    z_tc = q11za / eabar
    
    sfbar = q11za
    slbar = q11ya
    eifbar = q11zsqa
    eilbar = q11ysqa
    eiflbar = q11yza
    
    sigm2 = sigma*2.0
    gjbar = sigm2*(sigm2+cp)/ap
    sftbar = -sigm2*dp/ap
    sltbar = -sigm2*ep/ap
    satbar = sigm2*bp/ap
    
    ycm_sc =   rhoya/mass #wrt sc
    zcm_sc =   rhoza/mass #wrt sc
    
    iflap_sc = rhozsqa #wrt sc
    ilag_sc = rhoysqa   #wrt sc
    ifl_sc = rhoyza     #wrt sc
    
    # get section tc and cm
    
    ytc_ref =  y_tc + y_sc  #wrt the ref axes
    ztc_ref =  z_tc + z_sc  #wrt the ref axes
    
    ycm_ref =  ycm_sc + y_sc    #wrt the ref axes
    zcm_ref =  zcm_sc + z_sc    #wrt the ref axes
    
    # moments of inertia # about ref_parallel axes at cm
    
    iflap_cm = iflap_sc - mass*zcm_sc**2
    ilag_cm = ilag_sc - mass*ycm_sc**2
    ifl_cm = ifl_sc - mass*ycm_sc*zcm_sc
    
    # inertia principal axes orientation and moments of inertia
    
    m_inertia = 0.5*(ilag_cm + iflap_cm)
    r_inertia = np.sqrt(0.25*((ilag_cm-iflap_cm)**2) + ifl_cm**2)
    
    if (iflap_cm <= ilag_cm):
        iflap_eta = m_inertia - r_inertia
        ilag_zeta = m_inertia + r_inertia
    else:
        iflap_eta = m_inertia + r_inertia
        ilag_zeta = m_inertia - r_inertia

    if (ilag_cm == iflap_cm):
        th_pa = np.pi/4.0
        if (np.abs(ifl_cm/iflap_cm) < 1e-6):
            th_pa = 0.0
    else:
        th_pa = 0.5*np.abs(np.arctan(2.0*ifl_cm/(ilag_cm-iflap_cm)))

    if (np.abs(ifl_cm) < eps):
        th_pa = 0.0
    else:
        if (iflap_cm >= ilag_cm and ifl_cm > 0.):
            th_pa = -th_pa
        if (iflap_cm >= ilag_cm and ifl_cm < 0.):
            th_pa = th_pa
        if (iflap_cm < ilag_cm and ifl_cm > 0.):
            th_pa = th_pa
        if (iflap_cm < ilag_cm and ifl_cm < 0.):
            th_pa = -th_pa

    # elastic principal axes orientation and principal bending stiffneses

    em_stiff = 0.5*(eilbar + eifbar)
    er_stiff = np.sqrt(0.25*((eilbar-eifbar)**2) + eiflbar**2)
    
    if (eifbar <= eilbar):
        pflap_stff = em_stiff - er_stiff
        plag_stff = em_stiff + er_stiff
    else:
        pflap_stff = em_stiff + er_stiff
        plag_stff = em_stiff - er_stiff

    if (eilbar == eifbar):
        the_pa = np.pi/4.0
    else:
        the_pa = 0.5*np.abs(np.arctan(2.0*eiflbar/(eilbar-eifbar)))

    if (np.abs(eiflbar) < eps):
        the_pa = 0.0
    else:
        if (eifbar >= eilbar and eiflbar > 0.):
            the_pa = -the_pa
        if (eifbar >= eilbar and eiflbar < 0.):
            the_pa = the_pa
        if (eifbar < eilbar and eiflbar > 0.):
            the_pa = the_pa
        if (eifbar < eilbar and eiflbar < 0.):
            the_pa = -the_pa

    #---------------- end properties computation -----------

    # ---------- prepare outputs --------------
    id_form = 1  # hardwired for wt's

    if (id_form == 1):
        tw_iner = tw_aero - th_pa
        str_tw =  tw_aero - the_pa
        y_sc = -y_sc
        ytc_ref = -ytc_ref
        ycm_ref = -ycm_ref
    else:         # for h/c
        #       note: for h/c, th_aero input is +ve acc to h/c convention
        tw_iner = tw_aero + th_pa
        str_tw =  tw_aero + the_pa

    # conversions
    eiflbar = -eiflbar
    sfbar = -sfbar
    sltbar = -sltbar
    tw_iner = tw_iner*r2d

    return (eifbar, eilbar, gjbar, eabar, eiflbar, sfbar, slbar, sftbar, sltbar, satbar, z_sc, y_sc, ztc_ref, ytc_ref, mass, area, iflap_eta, ilag_zeta, tw_iner, zcm_ref, ycm_ref)

def seg_info(ch, rle, nseg, nseg_u, nseg_p, xnode_u, ynode_u, xnode_l, ynode_l, ndl1, ndu1, loc_web, weby_u, weby_l, n_scts, xsec_node):
    # NOTE: coord transformation from xaf-yaf to yre-zref and seg info

    # inputs
    # real(dbp), intent(in) :: ch, rle  # chord length, loc of l.e. (non-d wrt chord)
    # integer, intent(in) :: nseg, nseg_u, nseg_p  # total number of segs, no of segs on the upper surface, no of segs for both upper and lower surfaces
    # real(dbp), intent(in), dimension(300) :: xnode_u, ynode_u, xnode_l, ynode_l  # x,y nodes on upper/lower
    # integer, intent(in) :: ndl1, ndu1 # 1st seg lhs node number lower/upper surface
    # real(dbp), intent(in), dimension(:) :: loc_web, weby_u, weby_l  # x coord of web, y coord of web upper/lower
    # integer, intent(in), dimension(2) :: n_scts  # no of sectors on 'is' surf
    # integer, intent(in) :: nsecnode
    # real(dbp), dimension(2, nsecnode) :: xsec_node  # x coord of sect-i lhs on 's' surf

    # outputs
    '''
    isur = -1 * np.ones(nseg, dtype=np.int_)  # surf id
    thseg = -np.pi / 2.0 * np.ones(nseg)

    # Vectorized
    iseg = np.arange(nseg, dtype=np.int_)
    isur[iseg < nseg_p] = 1 # Do this first
    isur[iseg < nseg_u] = 0
    nd_a = np.zeros(nseg, dtype=np.int_)
    nd_a[iseg < nseg_p] = ndl1 + iseg[iseg < nseg_p] - nseg_u
    nd_a[iseg < nseg_u] = ndu1 + iseg[iseg < nseg_u]
    xa = xnode_u[nd_a]
    ya = ynode_u[nd_a]
    xb = xnode_u[nd_a + 1]
    yb = ynode_u[nd_a + 1]
    
    iweb = iseg[iseg >= nseg_p] - nseg_p
    xa[iseg >= nseg_p] = loc_web[iweb]
    xb[iseg >= nseg_p] = xa[iseg >= nseg_p]
    ya[iseg >= nseg_p] = weby_u[iweb]
    yb[iseg >= nseg_p] = weby_l[iweb]

    xba = xb - xa
    yba = ya - yb
    yseg = ch * (2. * rle - xa - xb) / 2.0  # yref coord of mid-seg pt (in r-frame)
    zseg = ch * (ya + yb) / 2.0  # zref coord of mid-seg pt (in r-frame)
    wseg = ch * np.sqrt(xba ** 2 + yba ** 2)

    thseg[isur >= 0] = np.arctan(yba[isur >= 0] / xba[isur >= 0])  # thseg +ve in new y-z ref frame
    
    idsect = np.zeros(nseg, dtype=np.int_)  # associated sect or web number
    idsect[iseg >= nseg_p] = iweb
    for iseg in range(nseg_p):  # seg numbering from le clockwise
        ks = isur[iseg]
        for i in range(n_scts[ks]):
            if xa[iseg] > (xsec_node[ks, i] - eps) and xb[iseg] < (xsec_node[ks, i + 1] + eps):
                idsect[iseg] = i
                break

    '''
    isur = np.zeros(nseg, dtype=np.int_)  # surf id
    thseg = np.zeros(nseg)
    idsect = np.zeros(nseg, dtype=np.int_)  # associated sect or web number
    yseg = np.zeros(nseg)  # y-ref of mid-seg point
    zseg = np.zeros(nseg)  # z-ref of mid-seg point
    wseg = np.zeros(nseg)  # seg width
    
    for iseg in range(nseg):  # seg numbering from le clockwise
        ks = -2
        if iseg < nseg_u:  # upper surface segs
            nd_a = ndu1 + iseg
            xa = xnode_u[nd_a]
            ya = ynode_u[nd_a]
            xb = xnode_u[nd_a + 1]
            yb = ynode_u[nd_a + 1]
            ks = 0
        elif iseg < nseg_p:  # lower surface segs
            nd_a = ndl1 + iseg - nseg_u
            xa = xnode_l[nd_a]  # xref of node toward le (in a/f ref frame)
            ya = ynode_l[nd_a]  # yref of node toward le (in new ref frame)
            xb = xnode_l[nd_a + 1]  # xref of node toward te (in a/f ref frame)
            yb = ynode_l[nd_a + 1]  # yref of node toward te (in new ref frame)
            ks = 1
        else:
            iweb = iseg - nseg_p
            xa = loc_web[iweb]
            xb = xa
            ya = weby_u[iweb]
            yb = weby_l[iweb]
            ks = -1

        if ks == -2:
            print(f'iseg={iseg}')
            raise ValueError('ERROR** unknown, contact NREL')

        isur[iseg] = ks

        if ks >= 0:  # id associated sect number
            icheck = True
            for i in range(n_scts[ks]):
                if xa > (xsec_node[ks, i] - eps) and xb < (xsec_node[ks, i + 1] + eps):
                    idsect[iseg] = i
                    icheck = False
                    break

            if icheck:
                print('ERROR** unknown, contact NREL')
        else:
            idsect[iseg] = iweb  # id associated web number

        xba = xb - xa
        yba = ya - yb
        yseg[iseg] = ch * (2. * rle - xa - xb) / 2.0  # yref coord of mid-seg pt (in r-frame)
        zseg[iseg] = ch * (ya + yb) / 2.0  # zref coord of mid-seg pt (in r-frame)
        wseg[iseg] = ch * np.sqrt(xba ** 2 + yba ** 2)

        if ks >= 0:  # id associated sect number
            thseg[iseg] = np.arctan(yba / xba)  # thseg +ve in new y-z ref frame
        else:
            thseg[iseg] = -np.pi / 2.0

    sthseg = np.sin(thseg)
    cthseg = np.cos(thseg)
    s2thseg = np.sin(2.0 * thseg)
    c2thseg = np.cos(2.0 * thseg)

    return isur, idsect, yseg, zseg, wseg, sthseg, cthseg, s2thseg, c2thseg


def tw_rate(sloc, tw_aero):
    th_prime = np.zeros(sloc.shape)  # vector of twist rates

    f0 = tw_aero[1:-1]
    f1 = tw_aero[0:-2]
    f2 = tw_aero[2:]
    h1 = sloc[1:-1] - sloc[0:-2]
    h2 = sloc[2:] - sloc[1:-1]
    th_prime[1:-1] = (h1*(f2-f0) + h2*(f0-f1))/(2.*h1*h2)

    #for i in range(1, naf-1):
    #    f0 = tw_aero[i]
    #    f1 = tw_aero[i-1]
    #    f2 = tw_aero[i+1]
    #    h1 = sloc[i] - sloc[i-1]
    #    h2 = sloc[i+1] - sloc[i]
    #    th_prime[i] = (h1*(f2-f0) + h2*(f0-f1))/(2.*h1*h2)

    th_prime[0] = (tw_aero[1]-tw_aero[0])/(sloc[1]-sloc[0])
    th_prime[-1] = (tw_aero[-1]-tw_aero[-2])/(sloc[-1]-sloc[-2])

    return th_prime


def q_bars(thp, q11, q22, q12, q66):
    ct = np.cos(thp)
    st = np.sin(thp)

    c2t = ct**2
    c3t = c2t * ct
    c4t = c3t * ct
    s2t = st**2
    s3t = s2t * st
    s4t = s3t * st
    s2thsq = 4.0 * s2t * c2t

    k11 = q11
    k22 = q22
    k12 = q12
    k66 = q66
    kmm = k11 - k12 - 2.0 * k66
    kmp = k12 - k22 + 2.0 * k66

    qbar11 = k11 * c4t + 0.5 * (k12 + 2.0 * k66) * s2thsq + k22 * s4t
    qbar22 = k11 * s4t + 0.5 * (k12 + 2.0 * k66) * s2thsq + k22 * c4t
    qbar12 = 0.25 * (k11 + k22 - 4.0 * k66) * s2thsq + k12 * (s4t + c4t)
    qbar16 = kmm * st * c3t + kmp * s3t * ct
    qbar26 = kmm * s3t * ct + kmp * st * c3t
    qbar66 = 0.25 * (kmm + k22 - k12) * s2thsq + k66 * (s4t + c4t)

    return qbar11, qbar22, qbar12, qbar16, qbar26, qbar66


def q_tildas(qbar11, qbar22, qbar12, qbar16, qbar26, qbar66):
    """Entries 11, 12 and 22 of the reduced stiffness"""
    return (
        qbar11 - qbar12**2 / qbar22,
        qbar16 - qbar12 * qbar26 / qbar22,
        qbar66 - qbar26**2 / qbar22,
    )
