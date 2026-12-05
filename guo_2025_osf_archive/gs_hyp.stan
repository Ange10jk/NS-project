functions{
  real ddm_choice(real choice, real b, real z, real v){
    real pdf;
    pdf = log(1 - (exp(-2 * b* z * v) - 1) / (exp(-2 * b * v) - 1)); 
    return pdf;
  }
  real softplus(real x){
    real act;
    act = log( 1 + exp(x));
    return act;
  }
}
data {
  int<lower=1> nt; // trial number
  vector[nt] choice; // choice data ,2 for ll/risk, 1 for sure/ss
  real outlier_sign[nt];
  real rt[nt]; // reaction time data
  vector[nt] itc_risk; // 1 for itc, 0 for risky 
  vector[nt] reward;
  vector[nt] delay;
  vector[nt] prob;
  vector[nt] amb;
  vector[nt] cg;//change mind index, 1 for one time button click, -1 for multiple button click
  real minrt; // min rt per participant
}
parameters {
  real alpha_raw;   // risky aversion parameterr
  real beta_risk;    // ambiguity aversion for risky task 
  real k_raw;      // discount rate 
  real beta_dd; // ambiguity aversion for delay discounting 
  real eta_dd_raw;
  real eta_risk_raw;
  real b_risk_raw;
  real b_dd_raw;
  real z_dd;
  real z_risk;
  real ndt_dd;
  real ndt_risk;
  real ndt_cg;
}

transformed parameters {
  real alpha;
  real k;
  real eta_dd;
  real eta_risk;
  real b_dd;
  real b_risk;
  vector[nt] v;
  alpha = exp(alpha_raw);
  k = exp(k_raw);
  eta_dd = exp(eta_dd_raw);
  b_risk = exp(b_risk_raw);
  b_dd = exp(b_dd_raw);
  eta_risk = exp(eta_risk_raw);
  for(t in 1:nt){
    if(itc_risk[t] == 1){
      v[t] = reward[t] / (1 + k*delay[t]) - beta_dd*amb[t]*200/2 - 5;
    }
    else{
     v[t] = (prob[t] - beta_risk*amb[t]/2) * pow(reward[t],alpha) - pow(5,alpha);
    }     
  }
  v = (itc_risk * eta_dd - (itc_risk-1)*eta_risk) .* v .* (choice*2 - 3);
}

model {
  real z_true;
  real ndt_true;
  real b_true;
  alpha_raw ~ std_normal();
  beta_risk ~ std_normal();
  beta_dd ~ std_normal();
  k_raw ~ std_normal();
  eta_dd_raw ~ std_normal();
  eta_risk_raw ~std_normal();
  b_dd_raw ~ std_normal();
  b_risk_raw ~ std_normal();
  z_dd ~ std_normal();
  z_risk ~ std_normal();
  ndt_dd ~ std_normal();
  ndt_risk ~std_normal();
  ndt_cg ~ std_normal();

  for(t in 1:nt){
    z_true = itc_risk[t] * (inv_logit(z_dd) * (choice[t] - 1) + (1-inv_logit(z_dd)) *-(choice[t] - 2)) - (itc_risk[t] - 1) * (inv_logit(z_risk)*(choice[t]-1)+(1-inv_logit(z_risk))*-(choice[t]-2));
    ndt_true = itc_risk[t]*(inv_logit(ndt_dd)*(minrt-0.01)+0.01)-(itc_risk[t]-1)*(inv_logit(ndt_risk)*(minrt-0.01)+0.01);
    ndt_true = ndt_true * (cg[t]+1)/2 - (cg[t]-1)/2 *(inv_logit(ndt_cg)*(minrt-0.01)+0.01);
    b_true = itc_risk[t]*b_dd - (itc_risk[t]-1)*b_risk;
    if(outlier_sign[t] == 1){
        rt[t] ~ wiener(b_true,ndt_true,z_true,v[t]);
    }
    else{
        target += ddm_choice(1,b_true,z_true,v[t]);
    }
  }
}

generated quantities {
  real log_lik[nt];
  real b_true;
  real z_true;
  real ndt_true;
  for(t in 1:nt){
    log_lik[t] = 0;
    b_true = itc_risk[t]*b_dd - (itc_risk[t]-1)*b_risk;
    z_true = itc_risk[t] * (inv_logit(z_dd) * (choice[t] - 1) + (1-inv_logit(z_dd)) *-(choice[t] - 2)) - (itc_risk[t] - 1) * (inv_logit(z_risk)*(choice[t]-1)+(1-inv_logit(z_risk))*-(choice[t]-2));
    ndt_true = itc_risk[t]*(inv_logit(ndt_dd)*(minrt-0.01)+0.01)-(itc_risk[t]-1)*(inv_logit(ndt_risk)*(minrt-0.01)+0.01);
    ndt_true = ndt_true * (cg[t]+1)/2 - (cg[t]-1)/2 *(inv_logit(ndt_cg)*(minrt-0.01)+0.01);
    if(outlier_sign[t] == 1){
        log_lik[t] =  wiener_lpdf(rt[t] | b_true,ndt_true,z_true,v[t]);
    }
    else{
        log_lik[t] = ddm_choice(1,b_true,z_true,v[t]);
    }
  }
}
