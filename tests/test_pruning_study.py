import copy
import math
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.c45_original import C45Tree, C45Node
from src.pruning import c45_error_estimate, error_based_prune, minimum_error_prune, pessimistic_error_prune, cost_complexity_path
from src.pruning_study import fit_families, METHODS, paired_uncertainty
from src.data import prepare_food_data, SOURCE_COLUMNS, CLASS_MAP, FEATURES


class PruningMechanics(unittest.TestCase):
    def test_c45_estimated_errors_special_cases(self):
        self.assertEqual(c45_error_estimate(0,0),0)
        self.assertAlmostEqual(c45_error_estimate(10,0,.25),10*(1-.25**.1))
        self.assertAlmostEqual(c45_error_estimate(10,10,.25),10)
        for n in [.1,1.,2.5,100.]:
            for e in [0.,n/2,n]:
                estimate=c45_error_estimate(n,e,.25)
                self.assertGreaterEqual(estimate,e)
                self.assertLessEqual(estimate,n)

    def test_ebp_actually_raises_and_recounts_on_parent_rows(self):
        X=pd.DataFrame({'x':[0.,0.,0.,0.,1.,1.,1.,1.,0.,1.], 'z':[0.]*8+[1.,1.]})
        y=np.array(['a']*4+['b']*4+['a','b'])
        tree=C45Tree(min_samples_leaf=1).fit(X,y)
        signal=copy.deepcopy(tree.root)
        # Explicit fixture with a redundant parent; no study results use this.
        parent=C45Node('N0',0,10.,{'a':5.,'b':5.},'a',is_leaf=False,feature='z',feature_i=1,threshold=0.,kind='numeric')
        parent.children={0:signal,1:C45Node('N0.1',1,2.,{'a':1.,'b':1.},'a')}
        parent.branch_weights={0:.8,1:.2}
        tree.root=parent
        error_based_prune(tree,X,y)
        self.assertTrue(any(r['action']=='raise' for r in tree.pruning_log_))
        self.assertEqual(tree.root.feature,'x')
        self.assertEqual(tree.root.n_samples,10.)
        self.assertEqual(sum(n.n_samples for n in tree.root.children.values()),10.)
        self.assertEqual(tree.predict(X).tolist(),y.tolist())
        self.assertEqual(tree.stats()['depth'],1)
        self.assertEqual(len({n.node_id for n in tree._nodes()}),tree.stats()['nodes'])

    def test_all_families_and_pruning_path(self):
        rng=np.random.default_rng(12)
        X=pd.DataFrame({'x':rng.normal(size=120),'z':rng.normal(size=120)})
        y=np.where(X.x>0,'A','B')
        y[::7]=np.where(y[::7]=='A','B','A')
        base=C45Tree(min_samples_leaf=2).fit(X,y)
        nodes=base.stats()['nodes']
        for operation in [pessimistic_error_prune,minimum_error_prune,lambda t:error_based_prune(t,X,y)]:
            model=operation(copy.deepcopy(base))
            self.assertLessEqual(model.stats()['nodes'],nodes)
            np.testing.assert_allclose(model.predict_proba(X).sum(axis=1),1.)
        path=cost_complexity_path(base)
        self.assertEqual(path[-1][1].stats()['nodes'],1)
        self.assertTrue(all(a[1].stats()['nodes']>b[1].stats()['nodes'] for a,b in zip(path,path[1:])))
        self.assertTrue(all(a[0]<=b[0]+1e-10 for a,b in zip(path,path[1:])))
        self.assertEqual(base.stats()['nodes'],nodes)

    def test_paired_uncertainty_uses_discordant_cases(self):
        y=np.array(['A','A','B','B'])
        result=paired_uncertainty(y,np.array(['B','A','A','B']),y,labels=['A','B'],repetitions=50)
        self.assertEqual(result['baseline_wrong_selected_correct'],2)
        self.assertEqual(result['baseline_correct_selected_wrong'],0)
        self.assertEqual(result['delta_accuracy'],.5)
        self.assertEqual(result['mcnemar_exact_two_sided_p'],.5)


class SlidePipelineTests(unittest.TestCase):
    def test_stage_order_real_transform_and_no_overlap(self):
        rows=[]
        for i in range(80):
            row={col:1. for col in SOURCE_COLUMNS}
            row.update(RecipeId=i,Name='sample',RecipeCategory=list(CLASS_MAP)[i%4],PrepTime='PT15M',CookTime='PT1H')
            rows.append(row)
        rows[0]['Calories']=-1
        rows[1]['PrepTime']=None
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'recipes.csv';pd.DataFrame(rows).to_csv(path,index=False)
            sample,audit,_=prepare_food_data(path,folder,max_per_class=10)
            self.assertEqual(audit.name.tolist(),['Cleaning','Integration','Transformation','Feature engineering & selection','Reduction','Splitting'])
            self.assertEqual(audit.iloc[0].rows_removed,2)
            self.assertTrue(sample.PrepMinutes.eq(15).all())
            self.assertTrue(sample.CookMinutes.eq(60).all())
            self.assertEqual(len(sample),40)
            splits=pd.read_csv(Path(folder)/'data/processed/food_splits.csv')
            self.assertEqual(splits.RecipeId.nunique(),len(splits))
            self.assertEqual(len(splits),len(sample))
            snapshots=pd.read_csv(Path(folder)/'outputs/tables/preprocessing_before_after.csv')
            self.assertEqual(set(snapshots.phase),{'before','after'})
            self.assertTrue(snapshots.loc[snapshots.step.eq(4)&snapshots.phase.eq('after'),'TotalMinutes_candidate'].eq(75).all())


if __name__=='__main__':
    unittest.main()
