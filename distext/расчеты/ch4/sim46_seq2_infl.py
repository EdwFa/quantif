import sim46_seq2 as S
for f in (1.05,1.08):
    S.CH[0]['n']=round(254*f); S.CH[1]['n']=round(324*f)
    a,ca=S.run((0.95,0.92)); b,cb=S.run((0.90,0.92))
    print(f, S.CH[0]['n'],S.CH[1]['n'],'мощность',round(a['pass_'],3),'ср.стоим',round(ca),'макс.стоим',5*S.CH[0]['n']+S.CH[1]['n'],'| Se на пороге С',round(b['pass_']*100,1),'НС',round(b['fail']*100,1),'стоим',round(cb))
