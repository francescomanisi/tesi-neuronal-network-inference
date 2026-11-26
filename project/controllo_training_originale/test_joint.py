import unittest
import numpy as np
from test_training import frame,PARAMS,TARGET
from joint_screen import JointScreen


class JointTests(unittest.TestCase):
 def data(self,n=8):
  d=frame(n);d['burst_numsubpeaks_mean']=d['burst_numsubpeaks_mean'].astype(float)
  d['_data_row']=np.arange(n)+1;d['params_settings.sim_time']=200.1;return d
 def test_all_six_features_required(self):
  d=self.data();d.loc[0,'burst_mean_fr_mean']=.8;d.loc[1,'burst_interval_mean']=60.
  s=JointScreen(TARGET,PARAMS);s(d);r,_=s.finish()
  self.assertEqual(r['gates']['primary']['joint'],6)
  self.assertEqual(r['gates']['primary']['timing'],7)
  self.assertEqual(r['gates']['primary']['morphology'],7)
 def test_censoring_duration_parameters_negative_subpeak(self):
  d=self.data();d.loc[0,'params_analysis.early_stopped']='True';d.loc[1,'params_settings.sim_time']=250
  d.loc[2,PARAMS[0]]=np.nan;d.loc[3,'burst_numsubpeaks_mean']=-.1
  s=JointScreen(TARGET,PARAMS);s(d);r,_=s.finish()
  self.assertEqual(r['counts']['temporal_eligible'],5);self.assertEqual(r['counts']['joint_eligible'],4)
 def test_empty_eligible_and_chunk_independence(self):
  d=self.data();d['burst_num']=0;s=JointScreen(TARGET,PARAMS);s(d)
  r,rows=s.finish();self.assertEqual(len(rows),0)
  d=self.data(50);a=JointScreen(TARGET,PARAMS);a(d);b=JointScreen(TARGET,PARAMS)
  b(d.iloc[:13]);b(d.iloc[13:]);ra,rowsa=a.finish();rb,rowsb=b.finish()
  self.assertEqual(ra,rb);self.assertEqual([r['_data_row'] for r in rowsa],[r['_data_row'] for r in rowsb])
 def test_worst_error_does_not_compensate(self):
  d=self.data(1);d.loc[0,'burst_numsubpeaks_mean']=10
  s=JointScreen(TARGET,PARAMS);s(d);r,rows=s.finish()
  self.assertEqual(r['gates']['primary']['joint'],0);self.assertGreater(rows[0]['worst_joint_error'],1)
  self.assertFalse(r['heldout_used_for_selection'])


if __name__=='__main__':unittest.main()
