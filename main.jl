using Pkg;Pkg.activate(".")
using LinearAlgebra,DifferentialEquations,ControlSystems 
using CairoMakie,Colors

# ---define types---
struct ControlParameters{F}
    ref::F
    K::Matrix{Float64}
    L::Matrix{Float64}
end

struct AllParameters{P}
    p_sys::Vector{Float64}
    p_ctrl::P
end 

# ---functions---
function getModel(p_sys)
    m1,m2,m3,k1,k2 = p_sys 
    M = Diagonal([m1,m2,m3])
    K = [-k1    k1      0.0
         k1     -k1-k2  k2
         0.0    k2      -k2]
    
    # A_aug matrix
    A_aug = zeros(7,7)
    A_aug[1:3,4:6] = I(3)
    A_aug[4:6,1:3] = inv(M)*K 
    A_aug[7,3] = -1.0

    # other matrices
    B_aug = vcat(zeros(3),inv(M)[:,1],0.0)
    B_r = vcat(zeros(6),1.0)
    C_aug = hcat(1.0,zeros(1,6))
    D = 0.0

    return A_aug,B_aug,B_r,C_aug,D
end

function eqs_threeMasses!(zD,z,p,t)
    # extract model, estimation, and control parameters
    x_aug = z[1:7]
    xHat_aug = z[8:14]
    p_sys = p.p_sys 
    p_ctrl = p.p_ctrl 

    A_aug,B_aug,B_r,C_aug,_ = getModel(p_sys)
    ref = p_ctrl.ref
    r = ref(t)
    K = p_ctrl.K 
    L = p_ctrl.L 

    # compute control input
    u = -K*xHat_aug 

    # governing equations of augmented state
    ## governing differential equations
    xD_aug = A_aug*x_aug+B_aug*u[1]+B_r*r
    
    ## state estimation
    A = A_aug[1:6,1:6]
    B = B_aug[1:6]
    C = C_aug[:,1:6]
    xHat = xHat_aug[1:6]
    xHatD = A*xHat+B*u[1]+L*(C_aug*x_aug-C*xHat)
    IHatD = r-xHat_aug[3]  # using estimated value here, since q₃ is not measured

    ## update zD 
    zD[1:7] = xD_aug
    zD[8:13] = xHatD 
    zD[14] = IHatD
end

function simulateDifferentICs(p;t_end=25.0,IC1=zeros(14),IC2=vcat(zeros(7),0.5,-0.5,0.5,zeros(4)))
    prob1 = ODEProblem(eqs_threeMasses!,IC1,(0,t_end),p)
    sol1 = solve(prob1,Tsit5())
    prob2 = ODEProblem(eqs_threeMasses!,IC2,(0,t_end),p)
    sol2 = solve(prob2,Tsit5())

    sols = Vector{ODESolution}(undef,2)
    sols[1] = sol1
    sols[2] = sol2

    return sols
end

function setAxes(figSize=(800,600),fontSize=17)
    fig = Figure(size=figSize,fontsize=fontSize)
    ax1 = Axis(fig[2,1:3];ylabel="q₁ (m)")
    ax2 = Axis(fig[3,1:3];ylabel="q₂ (m)")
    ax3 = Axis(fig[4,1:3];xlabel="Time (s)",ylabel="q₃ (m)")

    return fig,ax1,ax2,ax3
end

function plotResponse!(ax1,ax2,ax3,sol;color=:blue,label="")
    # plot response
    lines!(ax1,sol.t,sol[1,:];color=color,linewidth=2,label=label)
    lines!(ax2,sol.t,sol[2,:];color=color,linewidth=2)
    lines!(ax3,sol.t,sol[3,:];color=color,linewidth=2)
end

# ---basic parameters---
# system parameters
m1 = 1.0    # kg
m2 = 5.0    # kg
m3 = 10.0    # kg
k1 = 10.0  # N/m 
k2 = 5.0  # N/m
p_sys = [m1,m2,m3,k1,k2]

# LQR weights and Kalman filter covariances
Q = Diagonal([100,15,30,50,10,10,1000])    # cost functional: J[x,u] = ∫ xᵀQx+uᵀRu dt
R = 0.1
Q_n = I(6)  # nominal process noise covariance
R_n = 5.0   # nominal measurement noise covariance (trust dynamics => lower nominal process noise)

# ---control and estimation---
# state-space matrices
A_aug,B_aug,B_r,C_aug,D = getModel(p_sys)

# check controllability and observability
A = A_aug[1:6,1:6]
B = B_aug[1:6]
C = C_aug[:,1:6]
W_c = ctrb(A,B)
W_o = obsv(A,C)
println("is it controllable? $(rank(W_c) == 6)")
println("is it obvservable? $(rank(W_o) == 6)")

# LQR and Kalman gains
K = lqr(A_aug,B_aug,Q,R)
L = kalman(A,C,Q_n,R_n)

# ---simulations--- 
# fixed reference
ref(t) = 5.0 
p_ctrl = ControlParameters(ref,K,L)
p = AllParameters(p_sys,p_ctrl) 

sol1_perf,sol1_off = simulateDifferentICs(p)

# unit ramp reference 
ref(t) = t 
p_ctrl = ControlParameters(ref,K,L)
p = AllParameters(p_sys,p_ctrl) 

sol2_perf,sol2_off = simulateDifferentICs(p)

# sinusoid reference: r(t) = cos(t)
ref(t) = cos(t)
p_ctrl = ControlParameters(ref,K,L)
p = AllParameters(p_sys,p_ctrl) 

sol3_perf,sol3_off = simulateDifferentICs(p)

# ---plot responses---
# fixed
fig_fixed,ax1,ax2,ax3 = setAxes()
plotResponse!(ax1,ax2,ax3,sol1_perf;label="Perfect Initial Conditions")
plotResponse!(ax1,ax2,ax3,sol1_off;color=:red,label="State Estimates Starting with Offset")
Legend(fig_fixed[1,2],ax1)

# ramp 
fig_ramp,ax1,ax2,ax3 = setAxes()
plotResponse!(ax1,ax2,ax3,sol2_perf;label="Perfect Initial Conditions")
plotResponse!(ax1,ax2,ax3,sol2_off;color=:red,label="State Estimates Starting with Offset")
Legend(fig_ramp[1,2],ax1)

# sinusoid 
fig_sinusoid,ax1,ax2,ax3 = setAxes()
plotResponse!(ax1,ax2,ax3,sol3_perf;label="Perfect Initial Conditions")
plotResponse!(ax1,ax2,ax3,sol3_off;color=:red,label="State Estimates Starting with Offset")
Legend(fig_sinusoid[1,2],ax1)

# save plots
save("Response_Fixed.pdf",fig_fixed)
save("Response_Ramp.pdf",fig_ramp)
save("Response_Sinusoid.pdf",fig_sinusoid)