## attribute-wise model that includes the interaction term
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
  real w_r_r;   // weight for reward attribute in risky task;
  real w_p_r;   // weight for probability attribute in risky task
  real w_r_t;   // weight for reward attribute in itc task
  real w_t_t;   // weight for time attribute in itc task
  real w_amb_dd;
  real w_amb_risk;
  real w_inter_dd;
  real w_inter_risk;
  real b_dd;
  real b_risk;
  real z_dd;
  real z_risk;
  real ndt_dd;
  real ndt_risk;
  real ndt_cg;
}

transformed parameters {
  vector[nt] v;
  real b_dd_trans;
  real b_risk_trans;
  b_dd_trans = exp(b_dd);
  b_risk_trans = exp(b_risk);
  for(t in 1:nt){
    if(itc_risk[t] == 1){
      v[t] = w_r_t * (reward[t] - 5) - w_t_t * (delay[t])+ w_amb_dd* amb[t] + w_inter_dd* (reward[t] - 5)* (delay[t]);
    }
    else{
     v[t] = w_r_r * (reward[t] - 5) - w_p_r * prob[t] + w_amb_risk * amb[t]+ w_inter_risk * (reward[t] - 5)* prob[t];
    }     
  }
  v = v .* (choice*2 - 3);
}

model {
  real z_true;
  real ndt_true;
  real b_true;
  w_r_r ~ std_normal();
  w_p_r ~ std_normal();
  w_r_t ~ std_normal();
  w_t_t ~ std_normal();
  w_amb_dd ~std_normal();
  w_amb_risk ~ std_normal();
  w_inter_dd ~std_normal();
  w_inter_risk ~ std_normal();
  b_dd ~ std_normal();
  b_risk ~ std_normal();
  z_dd ~ std_normal();
  z_risk ~ std_normal();
  ndt_dd ~ std_normal();
  ndt_risk ~std_normal();
  ndt_cg ~ std_normal();

  for(t in 1:nt){
    z_true = itc_risk[t] * (inv_logit(z_dd) * (choice[t] - 1) + (1-inv_logit(z_dd)) *-(choice[t] - 2)) - (itc_risk[t] - 1) * (inv_logit(z_risk)*(choice[t]-1)+(1-inv_logit(z_risk))*-(choice[t]-2));
    ndt_true = itc_risk[t]*(inv_logit(ndt_dd)*(minrt-0.01)+0.01)-(itc_risk[t]-1)*(inv_logit(ndt_risk)*(minrt-0.01)+0.01);
    ndt_true = ndt_true * (cg[t]+1)/2 - (cg[t]-1)/2 *(inv_logit(ndt_cg)*(minrt-0.01)+0.01);
    b_true = itc_risk[t]*b_dd_trans - (itc_risk[t]-1)*b_risk_trans;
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
    b_true = itc_risk[t]*b_dd_trans - (itc_risk[t]-1)*b_risk_trans;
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
