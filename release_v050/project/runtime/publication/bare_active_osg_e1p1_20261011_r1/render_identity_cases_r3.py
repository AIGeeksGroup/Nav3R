"""Presentation-only: readable minus signs and non-overlapping headings; preserve r1/r2."""
import render_identity_cases_r2 as R
V=R.V
V.plt.rcParams['axes.unicode_minus']=False
original_main=V.main
def new_main():
    V.O=V.H/'identity_visual_r3'
    original_main()
V.main=new_main
original_layout=V.plt.Figure.tight_layout
def layout(self,*args,**kwargs):
    kwargs.setdefault('rect',[0,.01,1,.93])
    return original_layout(self,*args,**kwargs)
V.plt.Figure.tight_layout=layout
if __name__=='__main__':R.main()
