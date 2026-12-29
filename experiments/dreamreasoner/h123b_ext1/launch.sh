(
set -euo pipefail
umask 077
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo 'Need evgeniystep@ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
b="$PWD/out/aime2019_2026"
o="$b/dream_h123b_matched24_24576_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
locks="$HOME/.cache/dream_aime/gpu_locks"
test -x "$py"
for f in dream_h115_full_bf_replay_v1/h115_full.zip dream_h94_deferred_24576_v1/h94.zip dream_h35_bf_audit_24576_v1/h35.zip dream_attention_commit_0db22f27bf38/probe.py; do
 [[ -s "$b/$f" ]] || { echo "Missing $b/$f";exit 1; }
done
df -hP "$b"
(( $(df -B1 --output=avail "$b" | tail -1) >= 21474836480 )) || { echo "Disk reserve 20 GiB"; exit 75; }
mkdir -p "$o/results" "$locks"
exec 9>>"$o/queue.lock"
flock -n 9 || { echo "H123-B active in $o"; if [[ -s "$o/summary.txt" ]]; then cat "$o/summary.txt"; fi; exit 0; }
if [[ -f "$o/FINISHED" ]]; then (cd "$o"; sha256sum -c FINISHED; cat summary.txt); exit 0; fi
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$b/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$b/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$b/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$b/dream_qumix_b32_t09_g16384_holdout7_v1"
w=$(mktemp -d "$o/launch_XXXXXX")
cat > "$w/plan.json" <<'PLAN123'
[
{"state":"618717c231175a5ad0689ab129adec4f4b0007e3c7771492eb66785b3e52afd6","uid":"omni/3815","tag":"ext_01141_Q","kind":"Pure","pre_risk":"high","n":52,"block":69,"step":2,"A":2,"B":1,"need_E":0,"fid":"m156","quant":"Q","mode":"qumix_k4v4","ta":12452,"tb":6879,"vb":6879},
{"state":"78aaade4d33021fcf8998655e9d107111ab6615b0825f19ffda4228aa8b86267","uid":"omni/11","tag":"ext_01063_K","kind":"Pure","pre_risk":"lower","n":73,"block":80,"step":20,"A":24,"B":14,"need_E":0,"fid":"m104","quant":"K","mode":"dllm_kvq_k4v4","ta":264,"tb":26750,"vb":26750},
{"state":"64f32b23dac34c7a041e210dc3e9c52d06f907530a08d47eea98779703b2235d","uid":"omni/3903","tag":"ext_01153_K","kind":"Pure","pre_risk":"high","n":125,"block":146,"step":4,"A":12,"B":3,"need_E":0,"fid":"m168","quant":"K","mode":"dllm_kvq_k4v4","ta":4953,"tb":7987,"vb":7987},
{"state":"100fdfb807cb3d3955ea117763018aa8c5867045fd5d174e33c9b87478f91551","uid":"lcb/106","tag":"ext_00265_K","kind":"Pure","pre_risk":"lower","n":141,"block":180,"step":20,"A":13,"B":21,"need_E":1,"fid":"m016","quant":"K","mode":"dllm_kvq_k4v4","ta":304,"tb":12460,"vb":7800},
{"state":"df8d3a8864b0635ec788ba4c5300a18c6775f97fcafa0442aa953ffd040f173a","uid":"lcb/106","tag":"ext_00266_Q","kind":"Pure","pre_risk":"lower","n":142,"block":180,"step":20,"A":24,"B":19,"need_E":0,"fid":"m020","quant":"Q","mode":"qumix_k4v4","ta":429,"tb":2750,"vb":2750},
{"state":"f2323a8393d9e8f4834a6b5deeffe920f67cea383b9851693d2cc35d06c42594","uid":"omni/3793","tag":"ext_01138_K","kind":"Mixed","pre_risk":"high","n":147,"block":207,"step":20,"A":24,"B":25,"need_E":1,"fid":"m144","quant":"K","mode":"dllm_kvq_k4v4","ta":47175,"tb":518,"vb":6801},
{"state":"e0b8fc6398dcdf2b4256b3c03d9a596794b1e9b41901177f7740557dfebc42d2","uid":"lcb/106","tag":"ext_00266_Q","kind":"Pure","pre_risk":"high","n":151,"block":180,"step":29,"A":29,"B":30,"need_E":0,"fid":"m021","quant":"Q","mode":"qumix_k4v4","ta":594,"tb":537,"vb":537},
{"state":"604991494331030a450d8939d41dcae281acfeda99af8b3a940862c490f6faa7","uid":"omni/3903","tag":"ext_01153_K","kind":"Pure","pre_risk":"lower","n":230,"block":274,"step":3,"A":2,"B":3,"need_E":0,"fid":"m169","quant":"K","mode":"dllm_kvq_k4v4","ta":730,"tb":24,"vb":24},
{"state":"8f2c9da71dc5f848ba708a8b9f405b5ef2caf5346885732648ff914737f522e8","uid":"lcb/27","tag":"ext_00431_Q","kind":"Pure","pre_risk":"high","n":244,"block":276,"step":18,"A":17,"B":18,"need_E":1,"fid":"m076","quant":"Q","mode":"qumix_k4v4","ta":1817,"tb":12716,"vb":1815},
{"state":"dfdd376e635135f46aca44af431cf36ebb71e10d08fbaf2b4094798f0dfd7299","uid":"lcb/27","tag":"ext_00430_K","kind":"Pure","pre_risk":"high","n":246,"block":276,"step":22,"A":24,"B":23,"need_E":1,"fid":"m072","quant":"K","mode":"dllm_kvq_k4v4","ta":11936,"tb":8381,"vb":264},
{"state":"79aff05e6e3643a5eabccc4019377cdafe0b8fa9b0b78f22211d5fdb1cdcf88e","uid":"lcb/67","tag":"ext_00510_K","kind":"Pure","pre_risk":"high","n":258,"block":353,"step":8,"A":9,"B":11,"need_E":1,"fid":"m088","quant":"K","mode":"dllm_kvq_k4v4","ta":429,"tb":5827,"vb":2878},
{"state":"8fccd3ee29a9ade1ba17d428f4434d742ef31a8bd744b2979bdaa72717263ee4","uid":"lcb/124","tag":"ext_00304_Q","kind":"Mixed","pre_risk":"high","n":260,"block":280,"step":9,"A":8,"B":9,"need_E":0,"fid":"m036","quant":"Q","mode":"qumix_k4v4","ta":22513,"tb":897,"vb":897},
{"state":"731ec74f86ce4799db71febb0c626960f464525d4ba4c199b91b9d3df3d4b59b","uid":"lcb/162","tag":"ext_00381_Q","kind":"Pure","pre_risk":"lower","n":272,"block":298,"step":14,"A":19,"B":18,"need_E":0,"fid":"m068","quant":"Q","mode":"qumix_k4v4","ta":284,"tb":60,"vb":60},
{"state":"28fb0e20ee740ed8c9f70605eb77d3575b3e8f5d7fcaeb5d1545831029adf83a","uid":"lcb/141","tag":"ext_00335_K","kind":"Mixed","pre_risk":"lower","n":331,"block":397,"step":4,"A":5,"B":3,"need_E":1,"fid":"m040","quant":"K","mode":"dllm_kvq_k4v4","ta":582,"tb":600,"vb":1105},
{"state":"2cd57c81a3ce60c1711516b5f0c2dbad3c046af2aa6a4c14733fb525116fdcab","uid":"lcb/95","tag":"ext_00568_K","kind":"Mixed","pre_risk":"high","n":344,"block":354,"step":13,"A":16,"B":13,"need_E":1,"fid":"m096","quant":"K","mode":"dllm_kvq_k4v4","ta":315,"tb":1973,"vb":5157},
{"state":"dc8bba90acdccc1f4c5dac2f6ed81da735d70f4314b5ed3bb439ed06e4b71acf","uid":"lcb/27","tag":"ext_00430_K","kind":"Pure","pre_risk":"lower","n":380,"block":436,"step":3,"A":5,"B":2,"need_E":0,"fid":"m073","quant":"K","mode":"dllm_kvq_k4v4","ta":23921,"tb":1973,"vb":1973},
{"state":"d40d5abeda92cbc2db9cff9a1f1f61e0fcb0589514fa6d00e4e8d80ec18e841b","uid":"omni/1796","tag":"ext_01086_Q","kind":"Mixed","pre_risk":"high","n":383,"block":566,"step":16,"A":25,"B":26,"need_E":1,"fid":"m132","quant":"Q","mode":"qumix_k4v4","ta":22320,"tb":15,"vb":38999},
{"state":"c6ebcadc394f556505779d5f0fe1c36715ad7f6118e21cc3fa3dd319aeeb0e23","uid":"omni/1334","tag":"ext_01068_Q","kind":"Mixed","pre_risk":"high","n":394,"block":564,"step":3,"A":2,"B":3,"need_E":1,"fid":"m116","quant":"Q","mode":"qumix_k4v4","ta":30,"tb":714,"vb":2806},
{"state":"a9dd82d106406a7f4abb25b1311d51387798d6f78c34217082e838d7bf14db2a","uid":"omni/1796","tag":"ext_01085_K","kind":"Mixed","pre_risk":"high","n":449,"block":758,"step":14,"A":11,"B":27,"need_E":0,"fid":"m128","quant":"K","mode":"dllm_kvq_k4v4","ta":20,"tb":23,"vb":23},
{"state":"30c144c365eebea952dc73b49b86c1b53d586a6b4245b8cba34eb8a21968d247","uid":"omni/74","tag":"ext_01174_K","kind":"Mixed","pre_risk":"lower","n":478,"block":589,"step":3,"A":4,"B":5,"need_E":1,"fid":"m184","quant":"K","mode":"dllm_kvq_k4v4","ta":25,"tb":311,"vb":34508},
{"state":"cecc9c12b835b474b82aa35f903e1013ce2e008f2757a6cc84455a9c855d192f","uid":"omni/1796","tag":"ext_01085_K","kind":"Pure","pre_risk":"high","n":480,"block":790,"step":17,"A":30,"B":31,"need_E":1,"fid":"m129","quant":"K","mode":"dllm_kvq_k4v4","ta":17,"tb":16,"vb":20},
{"state":"8c65250c8ea3c4e2364fbf98680aaad44f36e7beeda97eb51d7dc14a12714378","uid":"lcb/124","tag":"ext_00304_Q","kind":"Pure","pre_risk":"high","n":481,"block":504,"step":15,"A":17,"B":18,"need_E":1,"fid":"m037","quant":"Q","mode":"qumix_k4v4","ta":1988,"tb":537,"vb":582},
{"state":"49f8be1086ace52c5ab3de4827af93cdff883db5b780af2f64db8e500cd3641b","uid":"lcb/148","tag":"ext_00350_Q","kind":"Mixed","pre_risk":"high","n":487,"block":546,"step":5,"A":5,"B":4,"need_E":1,"fid":"m052","quant":"Q","mode":"qumix_k4v4","ta":1948,"tb":4717,"vb":3271},
{"state":"d7e1e42b05fd31f61c5eb475d1c7a51095c71fbf074ccfe96d98d26ccb51148d","uid":"lcb/56","tag":"ext_00488_Q","kind":"Pure","pre_risk":"high","n":549,"block":767,"step":8,"A":7,"B":10,"need_E":0,"fid":"m084","quant":"Q","mode":"qumix_k4v4","ta":8704,"tb":54343,"vb":54343},
{"state":"1f4c0833c864c36a9bd3392124ffc15561711711e23e856eeb11ac0beb61d7f2","uid":"lcb/56","tag":"ext_00488_Q","kind":"Pure","pre_risk":"lower","n":570,"block":767,"step":29,"A":29,"B":28,"need_E":0,"fid":"m085","quant":"Q","mode":"qumix_k4v4","ta":1231,"tb":1494,"vb":1494},
{"state":"99d6e9ed5adfe3d7d352939d1ac1d2896fee22e792079ed8c685ca5c825a49ef","uid":"lcb/56","tag":"ext_00488_Q","kind":"Mixed","pre_risk":"high","n":592,"block":799,"step":19,"A":19,"B":18,"need_E":0,"fid":"m086","quant":"Q","mode":"qumix_k4v4","ta":13,"tb":66745,"vb":66745},
{"state":"e8c449dab9cd0821c0ee7b9507e41df1804359fab43d44ef1dd19f8fe8b9aab2","uid":"omni/1796","tag":"ext_01085_K","kind":"Mixed","pre_risk":"lower","n":595,"block":918,"step":13,"A":20,"B":19,"need_E":1,"fid":"m130","quant":"K","mode":"dllm_kvq_k4v4","ta":11,"tb":16,"vb":23},
{"state":"7df53186b9f57474b4e529f46356d4a6a98581b9a17095d15eaf024b10ed0f94","uid":"omni/792","tag":"ext_00252_K","kind":"Pure","pre_risk":"lower","n":619,"block":935,"step":17,"A":17,"B":19,"need_E":1,"fid":"m000","quant":"K","mode":"dllm_kvq_k4v4","ta":393,"tb":856,"vb":8},
{"state":"64e736e6ddfc57433d59a70449f126d15ccf5e13826f3382f1fadacb172a17b6","uid":"lcb/106","tag":"ext_00265_K","kind":"Pure","pre_risk":"high","n":666,"block":852,"step":5,"A":6,"B":8,"need_E":1,"fid":"m017","quant":"K","mode":"dllm_kvq_k4v4","ta":9211,"tb":897,"vb":264},
{"state":"7009fb5677aae3233c9e8715841dff30287393a95ed84331c0c1a05a39e94caf","uid":"omni/3815","tag":"ext_01141_Q","kind":"Mixed","pre_risk":"high","n":685,"block":869,"step":17,"A":18,"B":16,"need_E":1,"fid":"m157","quant":"Q","mode":"qumix_k4v4","ta":382,"tb":862,"vb":2629},
{"state":"ce9ad7543d69ec40f3b612804fad76e0a98cc163859b19ae12dc291d7bc19cf2","uid":"omni/792","tag":"ext_00253_Q","kind":"Pure","pre_risk":"high","n":701,"block":1031,"step":5,"A":5,"B":4,"need_E":0,"fid":"m004","quant":"Q","mode":"qumix_k4v4","ta":87,"tb":320,"vb":320},
{"state":"34ed263a68c59c5d436c87eb5f2d47015ae70a0928a6ed963ba47e577eeca081","uid":"omni/1796","tag":"ext_01085_K","kind":"Pure","pre_risk":"lower","n":716,"block":1110,"step":13,"A":25,"B":21,"need_E":0,"fid":"m131","quant":"K","mode":"dllm_kvq_k4v4","ta":28,"tb":5109,"vb":5109},
{"state":"cbccc26784fd2759a6b50cfc02c0a5a3b56204737f9a761abb40b67c0ec88aaf","uid":"lcb/141","tag":"ext_00335_K","kind":"Mixed","pre_risk":"high","n":724,"block":877,"step":21,"A":21,"B":20,"need_E":1,"fid":"m041","quant":"K","mode":"dllm_kvq_k4v4","ta":311,"tb":646,"vb":1184},
{"state":"02cf64d87ac05c21440a595c24238bdb5c64439a96f53052aafeeac3fe26e437","uid":"omni/1796","tag":"ext_01086_Q","kind":"Pure","pre_risk":"lower","n":724,"block":1046,"step":4,"A":7,"B":6,"need_E":0,"fid":"m133","quant":"Q","mode":"qumix_k4v4","ta":15,"tb":16,"vb":16},
{"state":"b111dbf05280d1a8b2d711b47e7c9885b64576c22a42ba0891b26510220f36ef","uid":"omni/1334","tag":"ext_01068_Q","kind":"Pure","pre_risk":"lower","n":746,"block":1140,"step":3,"A":7,"B":9,"need_E":0,"fid":"m117","quant":"Q","mode":"qumix_k4v4","ta":568,"tb":7,"vb":7},
{"state":"36c5cbcef397e2ea1e23d6825f6a9b222bee0c7dce078f47eaa93f443d61f556","uid":"omni/3815","tag":"ext_01141_Q","kind":"Pure","pre_risk":"lower","n":754,"block":965,"step":27,"A":19,"B":30,"need_E":0,"fid":"m158","quant":"Q","mode":"qumix_k4v4","ta":2987,"tb":1734,"vb":1734},
{"state":"22fe0b897e7238ff6592426f1560ed0f58334f2d5b38173d86d256118e433f24","uid":"omni/1334","tag":"ext_01067_K","kind":"Pure","pre_risk":"high","n":760,"block":1172,"step":7,"A":6,"B":7,"need_E":0,"fid":"m112","quant":"K","mode":"dllm_kvq_k4v4","ta":7196,"tb":1667,"vb":1667},
{"state":"831aadb097525eaa3fcafe5099c687230ee4aab794c1abe091a9e49b11153307","uid":"lcb/106","tag":"ext_00266_Q","kind":"Mixed","pre_risk":"high","n":776,"block":1012,"step":1,"A":0,"B":1,"need_E":1,"fid":"m022","quant":"Q","mode":"qumix_k4v4","ta":5443,"tb":3278,"vb":2710},
{"state":"ccd60c27f83b8aa3dcfa3f3f8507cfded6abdaad8fabb47b8cf69fec8ee9baa0","uid":"lcb/124","tag":"ext_00304_Q","kind":"Mixed","pre_risk":"lower","n":776,"block":824,"step":12,"A":16,"B":9,"need_E":0,"fid":"m038","quant":"Q","mode":"qumix_k4v4","ta":6043,"tb":2697,"vb":2697},
{"state":"f0497c3dee32fddbb2db747117e88abc5f0283e98ace041dc0b0ec30fe2bd2bc","uid":"lcb/141","tag":"ext_00336_Q","kind":"Mixed","pre_risk":"high","n":790,"block":1005,"step":4,"A":3,"B":4,"need_E":1,"fid":"m044","quant":"Q","mode":"qumix_k4v4","ta":16503,"tb":582,"vb":990},
{"state":"69db571714d4318670dc407f7db261f8e1214f3ff6d8a6099949d96dfe0f206b","uid":"lcb/56","tag":"ext_00487_K","kind":"Pure","pre_risk":"high","n":800,"block":1023,"step":29,"A":8,"B":9,"need_E":1,"fid":"m080","quant":"K","mode":"dllm_kvq_k4v4","ta":26992,"tb":26992,"vb":1231},
{"state":"3c9fd45f384f76396d77290148d6a1df217a556cab28533a2b43cc6822010e4f","uid":"omni/1527","tag":"ext_01075_Q","kind":"Pure","pre_risk":"lower","n":805,"block":1143,"step":14,"A":25,"B":27,"need_E":1,"fid":"m124","quant":"Q","mode":"qumix_k4v4","ta":3593,"tb":289,"vb":646},
{"state":"7e9c6938b48e46e5e2ca2d1a523d1a3522d6c19f8cea51d51654409a56e3d87f","uid":"omni/3994","tag":"ext_01161_Q","kind":"Pure","pre_risk":"lower","n":900,"block":1003,"step":20,"A":20,"B":19,"need_E":0,"fid":"m180","quant":"Q","mode":"qumix_k4v4","ta":13,"tb":74505,"vb":74505},
{"state":"a46cf7ad1e216342e897d5eeba09bca0747e348e23457c20f8a4da0b41d368a8","uid":"omni/792","tag":"ext_00253_Q","kind":"Mixed","pre_risk":"lower","n":943,"block":1383,"step":14,"A":25,"B":26,"need_E":1,"fid":"m005","quant":"Q","mode":"qumix_k4v4","ta":10250,"tb":2022,"vb":8168},
{"state":"5130d4a84e26019c57b5e131af4b5fc2eafdfa47b8552f62aa92882f1de1ca39","uid":"omni/1796","tag":"ext_01086_Q","kind":"Mixed","pre_risk":"lower","n":971,"block":1494,"step":7,"A":10,"B":8,"need_E":0,"fid":"m134","quant":"Q","mode":"qumix_k4v4","ta":28,"tb":504,"vb":504},
{"state":"d520fd6c0b9a8a9063b3db6e670f3b25bbd6f194c4e54dfe25ef85ff4906254c","uid":"omni/1796","tag":"ext_01086_Q","kind":"Pure","pre_risk":"high","n":974,"block":1494,"step":10,"A":12,"B":19,"need_E":0,"fid":"m135","quant":"Q","mode":"qumix_k4v4","ta":320,"tb":15,"vb":15},
{"state":"03a4dea7c912513738a7a68c7e8f51516d41065dbc307a6e2d16a5cc7aeba2a2","uid":"omni/3793","tag":"ext_01139_Q","kind":"Pure","pre_risk":"high","n":978,"block":1135,"step":18,"A":19,"B":20,"need_E":0,"fid":"m148","quant":"Q","mode":"qumix_k4v4","ta":1817,"tb":3250,"vb":3250},
{"state":"906f9a0cd93c4e47103f7718de152598de86599ea8512bd4110f788b938e97b2","uid":"omni/3830","tag":"ext_01145_Q","kind":"Mixed","pre_risk":"high","n":993,"block":1797,"step":9,"A":12,"B":11,"need_E":0,"fid":"m164","quant":"Q","mode":"qumix_k4v4","ta":28,"tb":308,"vb":308},
{"state":"3f97a0e2801f7ff76fb938f6df3b3e2b8817e1f3026fa955ca4effe8a032e7b4","uid":"lcb/56","tag":"ext_00487_K","kind":"Mixed","pre_risk":"high","n":997,"block":1407,"step":7,"A":12,"B":14,"need_E":1,"fid":"m081","quant":"K","mode":"dllm_kvq_k4v4","ta":3347,"tb":18,"vb":1932},
{"state":"4e926a2670ee4064b2c875822c6b4bd879b555a763e60efce76698e9b8c4ed2f","uid":"omni/11","tag":"ext_01063_K","kind":"Pure","pre_risk":"high","n":1029,"block":1200,"step":18,"A":21,"B":23,"need_E":0,"fid":"m105","quant":"K","mode":"dllm_kvq_k4v4","ta":8381,"tb":20,"vb":20},
{"state":"5452d240d2f91161cf4b0241a00a4bb4a6c854d2f66cc6b89fb66ce0fc7cf854","uid":"omni/1334","tag":"ext_01068_Q","kind":"Mixed","pre_risk":"lower","n":1054,"block":2036,"step":17,"A":25,"B":26,"need_E":1,"fid":"m118","quant":"Q","mode":"qumix_k4v4","ta":15,"tb":15,"vb":19703},
{"state":"11c14a7c95523eaf7702aa64b6b664cae5111d3f7496f225d4a20a6b9b122df0","uid":"omni/1334","tag":"ext_01068_Q","kind":"Pure","pre_risk":"high","n":1070,"block":2068,"step":8,"A":8,"B":7,"need_E":1,"fid":"m119","quant":"Q","mode":"qumix_k4v4","ta":281,"tb":537,"vb":1817},
{"state":"064cdbbb7fc2f1b04c9474917c79d13d71d9d4cc7096cb361bad9b09a493047d","uid":"lcb/67","tag":"ext_00511_Q","kind":"Mixed","pre_risk":"high","n":1098,"block":1345,"step":19,"A":21,"B":20,"need_E":0,"fid":"m092","quant":"Q","mode":"qumix_k4v4","ta":2779,"tb":1156,"vb":1156},
{"state":"e462452d3037be91c25e902c85964e50676dc06c1d40319297220906b3b5e698","uid":"lcb/95","tag":"ext_00568_K","kind":"Pure","pre_risk":"high","n":1155,"block":1218,"step":21,"A":23,"B":24,"need_E":1,"fid":"m097","quant":"K","mode":"dllm_kvq_k4v4","ta":320,"tb":320,"vb":966},
{"state":"5d9cba28b309d891a59d8c8ae80543cfb155422374119bfb135b6108a74c276d","uid":"omni/792","tag":"ext_00252_K","kind":"Mixed","pre_risk":"high","n":1163,"block":1543,"step":16,"A":21,"B":22,"need_E":1,"fid":"m001","quant":"K","mode":"dllm_kvq_k4v4","ta":17,"tb":15,"vb":284},
{"state":"023490ebe2dfd42f6046f611320f49374b1a066e186a9db9ac263a260a5ff1c8","uid":"lcb/56","tag":"ext_00488_Q","kind":"Mixed","pre_risk":"lower","n":1177,"block":1599,"step":2,"A":9,"B":3,"need_E":0,"fid":"m087","quant":"Q","mode":"qumix_k4v4","ta":16,"tb":11,"vb":11},
{"state":"a36fccab9cfb1612ad3b01aa4c1b02439e52ecbd8f3d1d92d9ff6e4565fb0ed8","uid":"omni/3815","tag":"ext_01140_K","kind":"Mixed","pre_risk":"high","n":1198,"block":1637,"step":3,"A":2,"B":4,"need_E":1,"fid":"m152","quant":"K","mode":"dllm_kvq_k4v4","ta":87,"tb":16,"vb":28675},
{"state":"2fef3a3660c495ea54c327bf108972473f63607b57d509be03bf061fc84b21e9","uid":"lcb/15","tag":"ext_00374_K","kind":"Mixed","pre_risk":"high","n":1230,"block":1562,"step":2,"A":1,"B":2,"need_E":1,"fid":"m056","quant":"K","mode":"dllm_kvq_k4v4","ta":1969,"tb":264,"vb":387},
{"state":"93877a5cb22d69b1ffee62f642269222980a7c0abe111b050b05f70eea53cb04","uid":"lcb/27","tag":"ext_00431_Q","kind":"Mixed","pre_risk":"high","n":1240,"block":1396,"step":30,"A":30,"B":29,"need_E":1,"fid":"m077","quant":"Q","mode":"qumix_k4v4","ta":12822,"tb":47713,"vb":14376},
{"state":"73741e72f7c1c2805249af3acd059717eed2cbb39a4334299d52dd6671f84a87","uid":"omni/74","tag":"ext_01175_Q","kind":"Pure","pre_risk":"lower","n":1248,"block":1517,"step":3,"A":2,"B":3,"need_E":0,"fid":"m188","quant":"Q","mode":"qumix_k4v4","ta":220,"tb":20,"vb":20},
{"state":"351bd19ade4f8dba6e22ed1b658402d6a367d30568b411ffac6103662c468c52","uid":"lcb/103","tag":"ext_00259_K","kind":"Mixed","pre_risk":"lower","n":1261,"block":1509,"step":2,"A":2,"B":1,"need_E":0,"fid":"m008","quant":"K","mode":"dllm_kvq_k4v4","ta":6788,"tb":504,"vb":504},
{"state":"aecd236861ec95e8f98552c7ec30bfc80e2b53cd70d7009bf4fbaab49922e39f","uid":"omni/3815","tag":"ext_01141_Q","kind":"Mixed","pre_risk":"lower","n":1262,"block":1605,"step":13,"A":13,"B":16,"need_E":1,"fid":"m159","quant":"Q","mode":"qumix_k4v4","ta":2677,"tb":311,"vb":11680},
{"state":"b14b3d11d4a15ad6f0d833d728d3ab5d78f4f88a35e80d1f22214a671d36553d","uid":"omni/3815","tag":"ext_01140_K","kind":"Pure","pre_risk":"high","n":1303,"block":1765,"step":3,"A":2,"B":3,"need_E":1,"fid":"m153","quant":"K","mode":"dllm_kvq_k4v4","ta":13,"tb":304,"vb":34239},
{"state":"ecf4f09eecda6abf089ea06bb4d6ede89a61c0ab3aaec341f3f5e9dac9b9c2b4","uid":"omni/3903","tag":"ext_01154_Q","kind":"Pure","pre_risk":"lower","n":1320,"block":1586,"step":15,"A":15,"B":17,"need_E":0,"fid":"m172","quant":"Q","mode":"qumix_k4v4","ta":220,"tb":6821,"vb":6821},
{"state":"680fe6aa42480d28f0f70fad537a90e5ce554d1643ff96072e14c6746e46b07f","uid":"lcb/27","tag":"ext_00431_Q","kind":"Pure","pre_risk":"lower","n":1332,"block":1524,"step":1,"A":0,"B":2,"need_E":0,"fid":"m078","quant":"Q","mode":"qumix_k4v4","ta":6771,"tb":1273,"vb":1273},
{"state":"520cefddef6cd47c8f8cec93cfd5d658497e49a495fabd1b7885f1b46d595ce3","uid":"omni/1334","tag":"ext_01067_K","kind":"Mixed","pre_risk":"high","n":1338,"block":2292,"step":4,"A":5,"B":7,"need_E":1,"fid":"m113","quant":"K","mode":"dllm_kvq_k4v4","ta":6783,"tb":387,"vb":374},
{"state":"883959b32b9be5814f08324c2a0f9399149db09808e64dbee2e9bd335846b9a2","uid":"omni/1334","tag":"ext_01067_K","kind":"Mixed","pre_risk":"lower","n":1356,"block":2324,"step":3,"A":4,"B":2,"need_E":0,"fid":"m114","quant":"K","mode":"dllm_kvq_k4v4","ta":15,"tb":422,"vb":422},
{"state":"94dc393592cc910a3a4d42ebc4ff61ace3ce82fbfe9b47243d9e5fb43ba49433","uid":"lcb/124","tag":"ext_00303_K","kind":"Pure","pre_risk":"lower","n":1369,"block":1560,"step":16,"A":15,"B":16,"need_E":0,"fid":"m032","quant":"K","mode":"dllm_kvq_k4v4","ta":705,"tb":311,"vb":311},
{"state":"2a808164cb5846b93e6cab7b1f476ad8b3f43e17b31631776762e1bff43c2831","uid":"omni/3994","tag":"ext_01160_K","kind":"Pure","pre_risk":"lower","n":1370,"block":1643,"step":12,"A":15,"B":17,"need_E":0,"fid":"m176","quant":"K","mode":"dllm_kvq_k4v4","ta":12460,"tb":293,"vb":293},
{"state":"3b5727a56097b9df58572f29e45d9d0ba683ba3eda824c4724b9d0fa2f93711e","uid":"lcb/141","tag":"ext_00336_Q","kind":"Pure","pre_risk":"high","n":1382,"block":1677,"step":22,"A":27,"B":30,"need_E":1,"fid":"m045","quant":"Q","mode":"qumix_k4v4","ta":9547,"tb":568,"vb":33251},
{"state":"e2533146369fd900757b23b9cd4ed28b2e3390ea0ad4e4c0270e18e015bb2e0b","uid":"lcb/110","tag":"ext_00275_Q","kind":"Pure","pre_risk":"high","n":1393,"block":2079,"step":2,"A":11,"B":10,"need_E":1,"fid":"m028","quant":"Q","mode":"qumix_k4v4","ta":279,"tb":46179,"vb":3983},
{"state":"8b1052701047e7bec97b7d3c71b7eba6595ac1fae98c126a9734674f64864f62","uid":"omni/792","tag":"ext_00253_Q","kind":"Pure","pre_risk":"lower","n":1405,"block":1959,"step":13,"A":15,"B":13,"need_E":0,"fid":"m006","quant":"Q","mode":"qumix_k4v4","ta":16,"tb":387,"vb":387},
{"state":"e188bd94776581f01edcd5f5958002709814b6ea69cf5ebe9ed5e69ec2b6ffbd","uid":"lcb/106","tag":"ext_00266_Q","kind":"Mixed","pre_risk":"lower","n":1410,"block":2420,"step":2,"A":11,"B":9,"need_E":0,"fid":"m023","quant":"Q","mode":"qumix_k4v4","ta":6718,"tb":2461,"vb":2461},
{"state":"b46e37b13dc4f503c5d457495c021c3a76ce138c68b51190af653ca4870677ee","uid":"omni/1527","tag":"ext_01074_K","kind":"Mixed","pre_risk":"high","n":1427,"block":2135,"step":27,"A":27,"B":26,"need_E":1,"fid":"m120","quant":"K","mode":"dllm_kvq_k4v4","ta":11936,"tb":279,"vb":1817},
{"state":"6f754febb499f73095d7ad487a4c6f19d9cbfa04385eb71b12e99a5db5edf5d4","uid":"omni/3793","tag":"ext_01139_Q","kind":"Mixed","pre_risk":"high","n":1434,"block":1615,"step":29,"A":31,"B":29,"need_E":1,"fid":"m149","quant":"Q","mode":"qumix_k4v4","ta":498,"tb":11,"vb":13},
{"state":"a22c246f56da3a0587df75195022486dd07d1086ba6a0e71b5229ae11ecd0431","uid":"lcb/67","tag":"ext_00510_K","kind":"Mixed","pre_risk":"high","n":1451,"block":1729,"step":19,"A":29,"B":31,"need_E":1,"fid":"m089","quant":"K","mode":"dllm_kvq_k4v4","ta":374,"tb":382,"vb":5827},
{"state":"d5770f382369d87a50480911328efd3c2c60617570f5a2c31b52e95229b0e7b0","uid":"omni/3660","tag":"ext_01130_Q","kind":"Mixed","pre_risk":"high","n":1466,"block":1908,"step":7,"A":8,"B":10,"need_E":1,"fid":"m140","quant":"Q","mode":"qumix_k4v4","ta":1654,"tb":1896,"vb":311},
{"state":"8b6c3965f0d262f209fc3444f2d1807defb4d2691e82843c27e49bcf166e096e","uid":"lcb/148","tag":"ext_00350_Q","kind":"Pure","pre_risk":"high","n":1472,"block":1826,"step":6,"A":10,"B":8,"need_E":1,"fid":"m053","quant":"Q","mode":"qumix_k4v4","ta":17,"tb":2308,"vb":6010},
{"state":"006821e71b5a9103907b0cca31bf72b3c130ff85f7f31dfb636e09940f55373e","uid":"omni/1334","tag":"ext_01067_K","kind":"Pure","pre_risk":"lower","n":1477,"block":2484,"step":15,"A":16,"B":13,"need_E":1,"fid":"m115","quant":"K","mode":"dllm_kvq_k4v4","ta":1988,"tb":1378,"vb":1931},
{"state":"284588dfef17be41bf59d887b74dae173c6c2b3c33cf39e96143b1db9ee7f7ef","uid":"lcb/15","tag":"ext_00375_Q","kind":"Pure","pre_risk":"high","n":1621,"block":1946,"step":12,"A":12,"B":14,"need_E":1,"fid":"m060","quant":"Q","mode":"qumix_k4v4","ta":1752,"tb":594,"vb":264},
{"state":"4066efce265502025af39abe50da7b0b7076c4acbb6d25ae94667c4a7ee55176","uid":"omni/792","tag":"ext_00252_K","kind":"Pure","pre_risk":"high","n":1660,"block":2183,"step":7,"A":7,"B":8,"need_E":0,"fid":"m002","quant":"K","mode":"dllm_kvq_k4v4","ta":1990,"tb":481,"vb":481},
{"state":"b0e0cb694cc3fdf44cf308f3a06d7af0f606c0b91cb7252a5d3110157c9fec93","uid":"omni/3903","tag":"ext_01153_K","kind":"Mixed","pre_risk":"high","n":1664,"block":2162,"step":16,"A":17,"B":18,"need_E":1,"fid":"m170","quant":"K","mode":"dllm_kvq_k4v4","ta":304,"tb":1632,"vb":5256},
{"state":"48f12362e22167662f122f29345b305f3d4ac531442bff17609415abae2caee5","uid":"lcb/27","tag":"ext_00430_K","kind":"Mixed","pre_risk":"lower","n":1681,"block":1972,"step":22,"A":25,"B":26,"need_E":1,"fid":"m074","quant":"K","mode":"dllm_kvq_k4v4","ta":8381,"tb":8381,"vb":2629},
{"state":"eb17aa4e77f4daf733eff9018838f69c0f4f5d407b1d3a99f21de2229f4368d3","uid":"omni/74","tag":"ext_01175_Q","kind":"Pure","pre_risk":"high","n":1749,"block":2093,"step":24,"A":25,"B":24,"need_E":1,"fid":"m189","quant":"Q","mode":"qumix_k4v4","ta":30,"tb":7646,"vb":17228},
{"state":"a09c12891d6180c67a1f9ce859f0f74c24c88584c3ac2ccf146add163f9d01bb","uid":"omni/3660","tag":"ext_01129_K","kind":"Mixed","pre_risk":"high","n":1757,"block":2132,"step":26,"A":28,"B":31,"need_E":1,"fid":"m136","quant":"K","mode":"dllm_kvq_k4v4","ta":1184,"tb":20,"vb":4734},
{"state":"dcc2477efaf7b18bf60449de66872371557477fec7464b0bf6405dde81132133","uid":"omni/3903","tag":"ext_01154_Q","kind":"Pure","pre_risk":"high","n":1800,"block":2162,"step":12,"A":11,"B":12,"need_E":0,"fid":"m173","quant":"Q","mode":"qumix_k4v4","ta":6771,"tb":594,"vb":594},
{"state":"2a68fc687ce15406c0146ea671e4bcd14e1768bf591685cf8f9e157df4122c92","uid":"omni/792","tag":"ext_00252_K","kind":"Mixed","pre_risk":"lower","n":1800,"block":2343,"step":5,"A":4,"B":5,"need_E":0,"fid":"m003","quant":"K","mode":"dllm_kvq_k4v4","ta":10740,"tb":2750,"vb":2750},
{"state":"5e18e1da11c2ba0cdb7597c9e4ab535c77c33dc3451d1f61741beb9cd09840a6","uid":"lcb/141","tag":"ext_00335_K","kind":"Pure","pre_risk":"high","n":1816,"block":2349,"step":18,"A":18,"B":17,"need_E":0,"fid":"m042","quant":"K","mode":"dllm_kvq_k4v4","ta":9179,"tb":12564,"vb":12564},
{"state":"8e7b3dab2c9575fd7105f85f64e9d87de95bd3933dd68d5f6c26c6ab67358054","uid":"lcb/67","tag":"ext_00511_Q","kind":"Pure","pre_risk":"high","n":1839,"block":2273,"step":16,"A":15,"B":16,"need_E":1,"fid":"m093","quant":"Q","mode":"qumix_k4v4","ta":25,"tb":293,"vb":582},
{"state":"6741e0fe2cdff6042f31ca65cffdf3d24346dbbdd036ddbd42d6994a61d26d76","uid":"lcb/67","tag":"ext_00511_Q","kind":"Mixed","pre_risk":"lower","n":1848,"block":2273,"step":25,"A":25,"B":24,"need_E":0,"fid":"m094","quant":"Q","mode":"qumix_k4v4","ta":897,"tb":3601,"vb":3601},
{"state":"b4001ec4c5736af6e19f725b4e9d9cd8133b8c73f6a2d0c692203eaeb1661a17","uid":"omni/11","tag":"ext_01064_Q","kind":"Mixed","pre_risk":"lower","n":1882,"block":2192,"step":20,"A":23,"B":21,"need_E":1,"fid":"m108","quant":"Q","mode":"qumix_k4v4","ta":1181,"tb":311,"vb":1172},
{"state":"be6f0e5c6888c4b728ecb6e4ab37c2df0ba1f556fc09893254da32175617a281","uid":"lcb/103","tag":"ext_00259_K","kind":"Pure","pre_risk":"lower","n":1929,"block":2373,"step":15,"A":27,"B":26,"need_E":1,"fid":"m009","quant":"K","mode":"dllm_kvq_k4v4","ta":3123,"tb":14060,"vb":2968},
{"state":"21de8152aedff3f214ca10d22f6207d8cc054e424589d57a98cbfed7255c7b70","uid":"omni/3830","tag":"ext_01145_Q","kind":"Mixed","pre_risk":"lower","n":1981,"block":3717,"step":4,"A":17,"B":18,"need_E":0,"fid":"m165","quant":"Q","mode":"qumix_k4v4","ta":220,"tb":16,"vb":16},
{"state":"5c22d3283a3af27f8cdc53c985c5812a7e82f534a8353ebf21890fd4ac9ceef8","uid":"omni/11","tag":"ext_01063_K","kind":"Mixed","pre_risk":"lower","n":1983,"block":2352,"step":15,"A":19,"B":17,"need_E":1,"fid":"m106","quant":"K","mode":"dllm_kvq_k4v4","ta":949,"tb":11284,"vb":26897},
{"state":"1b50d5031bb66e352888f2584aa7e3df276159b0aedf2e7ae72baa2400d333b8","uid":"lcb/162","tag":"ext_00380_K","kind":"Pure","pre_risk":"lower","n":2009,"block":2218,"step":13,"A":15,"B":14,"need_E":1,"fid":"m064","quant":"K","mode":"dllm_kvq_k4v4","ta":701,"tb":701,"vb":1973},
{"state":"a365d713105ab3a6b98ced5f327bc9ce5e5489e094050ad1735f996b2d6b91b2","uid":"omni/3793","tag":"ext_01138_K","kind":"Pure","pre_risk":"high","n":2026,"block":2287,"step":10,"A":9,"B":11,"need_E":0,"fid":"m145","quant":"K","mode":"dllm_kvq_k4v4","ta":518,"tb":6978,"vb":6978},
{"state":"43b68ba527fb59dab8d201941812c406a91811207783d48c7fc2cda8d7733367","uid":"omni/3994","tag":"ext_01161_Q","kind":"Mixed","pre_risk":"high","n":2026,"block":2347,"step":20,"A":27,"B":25,"need_E":1,"fid":"m181","quant":"Q","mode":"qumix_k4v4","ta":2572,"tb":892,"vb":600},
{"state":"80eccbd31b1705e3da6cbec483e8282e0746a26b6c18397764060ba87b98dd50","uid":"omni/1527","tag":"ext_01075_Q","kind":"Pure","pre_risk":"high","n":2116,"block":3223,"step":2,"A":2,"B":3,"need_E":0,"fid":"m125","quant":"Q","mode":"qumix_k4v4","ta":284,"tb":7851,"vb":7851},
{"state":"4cd9e3a7ec4e2965b320ae89aa4ca35a40b16b7b02eb3468bd3aa70ea7c0fe6c","uid":"omni/3793","tag":"ext_01139_Q","kind":"Mixed","pre_risk":"lower","n":2133,"block":2415,"step":10,"A":13,"B":12,"need_E":0,"fid":"m150","quant":"Q","mode":"qumix_k4v4","ta":2664,"tb":653,"vb":653},
{"state":"f07d24d416a09e9acf2c5db335722bd1b63385386a13313e59f41c7b35f1ad24","uid":"lcb/103","tag":"ext_00260_Q","kind":"Pure","pre_risk":"high","n":2187,"block":2629,"step":24,"A":23,"B":24,"need_E":1,"fid":"m012","quant":"Q","mode":"qumix_k4v4","ta":5486,"tb":5486,"vb":646},
{"state":"b242a4eb965a17526e77204f5cba2f7850b278e9e3d994a570066deea775cdc3","uid":"lcb/56","tag":"ext_00487_K","kind":"Pure","pre_risk":"lower","n":2193,"block":3551,"step":5,"A":5,"B":4,"need_E":0,"fid":"m082","quant":"K","mode":"dllm_kvq_k4v4","ta":323,"tb":11,"vb":11},
{"state":"d90b9c2568a65f442e5edd4e833215ba3094c47da3918ccce205a82e7c52af20","uid":"omni/3660","tag":"ext_01130_Q","kind":"Pure","pre_risk":"high","n":2321,"block":3060,"step":14,"A":23,"B":21,"need_E":0,"fid":"m141","quant":"Q","mode":"qumix_k4v4","ta":382,"tb":537,"vb":537},
{"state":"04237e6c8186934149cad4633433364ea10c021216192a675a6546623b563e2b","uid":"lcb/141","tag":"ext_00335_K","kind":"Pure","pre_risk":"lower","n":2379,"block":3341,"step":3,"A":8,"B":7,"need_E":0,"fid":"m043","quant":"K","mode":"dllm_kvq_k4v4","ta":1565,"tb":4938,"vb":4938},
{"state":"dd366433a907f8f94e9453c1e448d0a9c74c9585cd710a8dfa70fcf36125ff8d","uid":"lcb/124","tag":"ext_00303_K","kind":"Mixed","pre_risk":"high","n":2388,"block":2968,"step":22,"A":26,"B":28,"need_E":0,"fid":"m033","quant":"K","mode":"dllm_kvq_k4v4","ta":95611,"tb":25,"vb":25},
{"state":"13beec7693ebb23c2aa94746bacdbbb8846c58c2e76b0d029e8ff90c2dddaa1b","uid":"lcb/124","tag":"ext_00303_K","kind":"Pure","pre_risk":"high","n":2420,"block":3000,"step":27,"A":30,"B":26,"need_E":0,"fid":"m034","quant":"K","mode":"dllm_kvq_k4v4","ta":2436,"tb":3553,"vb":3553},
{"state":"3013cf45e94c17a800d552a585a8ab295f0f39af50032ac403f4cd68c12671bf","uid":"lcb/141","tag":"ext_00336_Q","kind":"Mixed","pre_risk":"lower","n":2424,"block":3277,"step":13,"A":19,"B":6,"need_E":0,"fid":"m046","quant":"Q","mode":"qumix_k4v4","ta":582,"tb":35408,"vb":35408},
{"state":"c1bc6da8f27fb6048a01fb83a1ae6cea7436ac46f25d21195a5be07ec9abf607","uid":"lcb/56","tag":"ext_00487_K","kind":"Mixed","pre_risk":"lower","n":2544,"block":4159,"step":16,"A":23,"B":22,"need_E":0,"fid":"m083","quant":"K","mode":"dllm_kvq_k4v4","ta":63,"tb":198,"vb":198},
{"state":"cb6860f9c95d0f74f3e5d672da717f625df864000d01e91d75f914b8957f35f7","uid":"omni/3793","tag":"ext_01138_K","kind":"Pure","pre_risk":"lower","n":2556,"block":2863,"step":3,"A":1,"B":3,"need_E":0,"fid":"m146","quant":"K","mode":"dllm_kvq_k4v4","ta":7949,"tb":1372,"vb":1372},
{"state":"5d2185382e84c64777d95630833ff2532f3ff180ae59bd8663cbcdcbe32cb6c5","uid":"lcb/95","tag":"ext_00568_K","kind":"Mixed","pre_risk":"lower","n":2596,"block":3010,"step":5,"A":6,"B":5,"need_E":0,"fid":"m098","quant":"K","mode":"dllm_kvq_k4v4","ta":4065,"tb":311,"vb":311},
{"state":"53a42ba92af97726491d74f474887bdc34ac97c9614f8646e3b3140cd720f8d7","uid":"omni/792","tag":"ext_00253_Q","kind":"Mixed","pre_risk":"high","n":2599,"block":4103,"step":18,"A":23,"B":24,"need_E":1,"fid":"m007","quant":"Q","mode":"qumix_k4v4","ta":35408,"tb":13824,"vb":393},
{"state":"1dd30b96874324b9688e66f8cc5e57c1f3cef3183d9c66b9f7b743deac1845be","uid":"omni/3660","tag":"ext_01130_Q","kind":"Pure","pre_risk":"lower","n":2633,"block":3508,"step":4,"A":4,"B":11,"need_E":0,"fid":"m142","quant":"Q","mode":"qumix_k4v4","ta":387,"tb":21,"vb":21},
{"state":"ff589f892751a709c005794869a583788f2dc8fe1b0e0f41a615b81ae8137fdc","uid":"omni/1527","tag":"ext_01074_K","kind":"Mixed","pre_risk":"lower","n":2642,"block":4119,"step":5,"A":13,"B":14,"need_E":1,"fid":"m121","quant":"K","mode":"dllm_kvq_k4v4","ta":67691,"tb":7946,"vb":11538},
{"state":"d157976b5fc51f8c49a126d10049ced01805beeab16ebf22482e70a5bd0efb31","uid":"lcb/106","tag":"ext_00265_K","kind":"Mixed","pre_risk":"lower","n":2656,"block":3444,"step":24,"A":27,"B":30,"need_E":0,"fid":"m018","quant":"K","mode":"dllm_kvq_k4v4","ta":9873,"tb":10,"vb":10},
{"state":"6fa0441d9027a52b18e21de0d45c85e594ec4b893ded5d47b8d2637abeba7b40","uid":"omni/1527","tag":"ext_01075_Q","kind":"Mixed","pre_risk":"high","n":2658,"block":4375,"step":2,"A":5,"B":4,"need_E":1,"fid":"m126","quant":"Q","mode":"qumix_k4v4","ta":308,"tb":7281,"vb":8704},
{"state":"f4ef6d749576b59cdbf415cb89f42288f51142aae663100ccb6842477755ff17","uid":"omni/1527","tag":"ext_01074_K","kind":"Pure","pre_risk":"high","n":2715,"block":4407,"step":20,"A":23,"B":21,"need_E":1,"fid":"m122","quant":"K","mode":"dllm_kvq_k4v4","ta":382,"tb":308,"vb":3040},
{"state":"4c8c9824b09307b0185059849c9245c631f46864cb017103fda496261dc17bf4","uid":"omni/3830","tag":"ext_01145_Q","kind":"Pure","pre_risk":"high","n":2724,"block":5157,"step":1,"A":2,"B":1,"need_E":0,"fid":"m166","quant":"Q","mode":"qumix_k4v4","ta":220,"tb":614,"vb":614},
{"state":"8e7f781d340ff7c7a445f36826315404939321b308783ad95fe774d290f4f07f","uid":"lcb/27","tag":"ext_00430_K","kind":"Mixed","pre_risk":"high","n":2746,"block":3284,"step":13,"A":12,"B":17,"need_E":0,"fid":"m075","quant":"K","mode":"dllm_kvq_k4v4","ta":518,"tb":15,"vb":15},
{"state":"7cb30953ef0caf9fb673fefbbba5962fe184dee191bce106526696f3ed57f7f1","uid":"omni/3660","tag":"ext_01130_Q","kind":"Mixed","pre_risk":"lower","n":2746,"block":3636,"step":17,"A":23,"B":21,"need_E":0,"fid":"m143","quant":"Q","mode":"qumix_k4v4","ta":293,"tb":264,"vb":264},
{"state":"d29c34b3550ff1ffe7810ddc0fd047bcc7cd20505196ad9ac7d4a105d318429e","uid":"lcb/15","tag":"ext_00374_K","kind":"Pure","pre_risk":"high","n":2747,"block":3834,"step":19,"A":22,"B":24,"need_E":1,"fid":"m057","quant":"K","mode":"dllm_kvq_k4v4","ta":274,"tb":15,"vb":320},
{"state":"67bff310f8b570b19ea04864b7610b502d90c84eae7289022b3aeccb00d2eb8c","uid":"omni/3994","tag":"ext_01161_Q","kind":"Mixed","pre_risk":"lower","n":2752,"block":3211,"step":23,"A":26,"B":25,"need_E":0,"fid":"m182","quant":"Q","mode":"qumix_k4v4","ta":11,"tb":308,"vb":308},
{"state":"412067e01e768dbbc10034dcfa7f62658a84d435b9392db85c0316deb0ff5e30","uid":"omni/3815","tag":"ext_01140_K","kind":"Pure","pre_risk":"lower","n":2785,"block":3685,"step":6,"A":20,"B":22,"need_E":0,"fid":"m154","quant":"K","mode":"dllm_kvq_k4v4","ta":279,"tb":3745,"vb":3745},
{"state":"051059597bf7773dd16b7682673e04e94fae763f717ab754342d5d5e824a919f","uid":"lcb/148","tag":"ext_00350_Q","kind":"Mixed","pre_risk":"lower","n":2854,"block":3362,"step":13,"A":5,"B":10,"need_E":1,"fid":"m054","quant":"Q","mode":"qumix_k4v4","ta":1817,"tb":990,"vb":1855},
{"state":"cdf3f5e6df4175f1eb382c4253cd755b03d1be0975daff2d1821f2303a33787b","uid":"lcb/148","tag":"ext_00350_Q","kind":"Pure","pre_risk":"lower","n":2868,"block":3362,"step":27,"A":30,"B":29,"need_E":1,"fid":"m055","quant":"Q","mode":"qumix_k4v4","ta":320,"tb":320,"vb":311},
{"state":"5812a6362d139a772a357f6387d15bf543399f145b56832f103484cc77a67114","uid":"omni/3793","tag":"ext_01138_K","kind":"Mixed","pre_risk":"lower","n":2901,"block":3215,"step":23,"A":15,"B":18,"need_E":0,"fid":"m147","quant":"K","mode":"dllm_kvq_k4v4","ta":369,"tb":11,"vb":11},
{"state":"90da2ce08733ec430f8b13b097c7e890d5e051083b7f52658cf4ab03674e73d1","uid":"omni/3815","tag":"ext_01140_K","kind":"Mixed","pre_risk":"lower","n":2911,"block":3909,"step":15,"A":25,"B":28,"need_E":0,"fid":"m155","quant":"K","mode":"dllm_kvq_k4v4","ta":7411,"tb":279,"vb":279},
{"state":"3d40490702298f1dce23034fe5baec9314d032b88f66e33150a5285e49723ef5","uid":"omni/3994","tag":"ext_01160_K","kind":"Pure","pre_risk":"high","n":2920,"block":3627,"step":6,"A":5,"B":7,"need_E":0,"fid":"m177","quant":"K","mode":"dllm_kvq_k4v4","ta":1990,"tb":382,"vb":382},
{"state":"3b0ebfa71d7126040106edee558326fee7681fe2e5c4172ff14780c4db50eaf9","uid":"lcb/15","tag":"ext_00374_K","kind":"Pure","pre_risk":"lower","n":2986,"block":4154,"step":12,"A":13,"B":11,"need_E":0,"fid":"m058","quant":"K","mode":"dllm_kvq_k4v4","ta":279,"tb":13295,"vb":13295},
{"state":"0c0454151e5e0b85175968f11d8c61d332821b4f2648cc39ecadc94252bc052d","uid":"lcb/162","tag":"ext_00380_K","kind":"Pure","pre_risk":"high","n":3029,"block":3370,"step":6,"A":11,"B":10,"need_E":0,"fid":"m065","quant":"K","mode":"dllm_kvq_k4v4","ta":7798,"tb":678,"vb":678},
{"state":"7763fdb9bef2fbd197ec17fbb439e35521b3d35c99fcdda85b58785b8f27d464","uid":"omni/74","tag":"ext_01175_Q","kind":"Mixed","pre_risk":"high","n":3077,"block":3629,"step":14,"A":14,"B":13,"need_E":0,"fid":"m190","quant":"Q","mode":"qumix_k4v4","ta":12822,"tb":4960,"vb":4960},
{"state":"224630948e5422dde3d12e831dd09b06d4a345ced694cf930d127799b8a5cb6e","uid":"omni/3793","tag":"ext_01139_Q","kind":"Pure","pre_risk":"lower","n":3097,"block":3599,"step":17,"A":26,"B":25,"need_E":1,"fid":"m151","quant":"Q","mode":"qumix_k4v4","ta":13553,"tb":369,"vb":315},
{"state":"a6a0bbdf2a70f9fe30dd43845bef0e87f189475656c72e493137440ddfdb60eb","uid":"lcb/141","tag":"ext_00336_Q","kind":"Pure","pre_risk":"lower","n":3148,"block":4461,"step":10,"A":29,"B":27,"need_E":0,"fid":"m047","quant":"Q","mode":"qumix_k4v4","ta":1565,"tb":11,"vb":11},
{"state":"033445b0dd4290bf786a4237fe2c0bc81d6c4ee37b42f6aa52efc691c1323f5a","uid":"lcb/15","tag":"ext_00375_Q","kind":"Mixed","pre_risk":"high","n":3174,"block":3738,"step":24,"A":24,"B":25,"need_E":1,"fid":"m061","quant":"Q","mode":"qumix_k4v4","ta":73849,"tb":264,"vb":315},
{"state":"46c7c0fed5fcfc360cedf6cc9f5f571027a6c8f5bc235f08404933032d74c69d","uid":"omni/3830","tag":"ext_01144_K","kind":"Pure","pre_risk":"lower","n":3178,"block":5317,"step":2,"A":3,"B":10,"need_E":0,"fid":"m160","quant":"K","mode":"dllm_kvq_k4v4","ta":2971,"tb":86167,"vb":86167},
{"state":"983783246807f513ee9898b17a3a626056a63c601c630176436a302a3e1d7201","uid":"lcb/103","tag":"ext_00260_Q","kind":"Mixed","pre_risk":"high","n":3217,"block":3941,"step":7,"A":8,"B":7,"need_E":1,"fid":"m013","quant":"Q","mode":"qumix_k4v4","ta":3019,"tb":582,"vb":8692},
{"state":"6aa2f071686e373e7ec03911c1106ff7c75787c28df3cee8fae7853dbc131d4f","uid":"lcb/103","tag":"ext_00259_K","kind":"Mixed","pre_risk":"high","n":3237,"block":3877,"step":25,"A":26,"B":27,"need_E":1,"fid":"m010","quant":"K","mode":"dllm_kvq_k4v4","ta":19594,"tb":1760,"vb":502},
{"state":"7b84490865e00d2f03d14947c5a15a7148f844a54401df731bca33c5cd6a7b41","uid":"lcb/15","tag":"ext_00374_K","kind":"Mixed","pre_risk":"lower","n":3279,"block":4506,"step":3,"A":4,"B":3,"need_E":1,"fid":"m059","quant":"K","mode":"dllm_kvq_k4v4","ta":279,"tb":13295,"vb":28273},
{"state":"75f2a6ed8c1c780bc1c8eb05c60a6eb8432ff1fbdc5ebaeebf7952f4f774d619","uid":"lcb/124","tag":"ext_00304_Q","kind":"Pure","pre_risk":"lower","n":3299,"block":3832,"step":19,"A":20,"B":19,"need_E":1,"fid":"m039","quant":"Q","mode":"qumix_k4v4","ta":2436,"tb":6043,"vb":1817},
{"state":"c3765f6736cf8167abc8165ea60ab4e28b503dae10c500193ed37b36cc7fed59","uid":"omni/3903","tag":"ext_01153_K","kind":"Mixed","pre_risk":"lower","n":3319,"block":4434,"step":13,"A":0,"B":22,"need_E":0,"fid":"m171","quant":"K","mode":"dllm_kvq_k4v4","ta":34887,"tb":12822,"vb":12822},
{"state":"a87a3a1f45ff0e804e55590b59b992ff7867d9a4c4cda9c650200e5dc78f6f34","uid":"omni/1527","tag":"ext_01075_Q","kind":"Mixed","pre_risk":"lower","n":3324,"block":5751,"step":5,"A":18,"B":20,"need_E":0,"fid":"m127","quant":"Q","mode":"qumix_k4v4","ta":31140,"tb":328,"vb":328},
{"state":"ec7528375da719c7cedbc80425df03f63c9a76ac09c3675e5d564c5d9bd8410e","uid":"omni/1527","tag":"ext_01074_K","kind":"Pure","pre_risk":"lower","n":3357,"block":6199,"step":10,"A":15,"B":20,"need_E":0,"fid":"m123","quant":"K","mode":"dllm_kvq_k4v4","ta":382,"tb":17,"vb":17},
{"state":"6e6d6405ead0573c496ecb39cb0e420ef3128b42411cd399148604b0a8a96a8b","uid":"omni/11","tag":"ext_01063_K","kind":"Mixed","pre_risk":"high","n":3384,"block":4080,"step":3,"A":4,"B":2,"need_E":0,"fid":"m107","quant":"K","mode":"dllm_kvq_k4v4","ta":19323,"tb":279,"vb":279},
{"state":"75e8f058fb3f1c28832eb0cf0ab5c0d5b04729f4bf645fcbe5fc3f9957bfdbfd","uid":"omni/3830","tag":"ext_01144_K","kind":"Mixed","pre_risk":"high","n":3385,"block":5637,"step":16,"A":17,"B":18,"need_E":1,"fid":"m161","quant":"K","mode":"dllm_kvq_k4v4","ta":481,"tb":525,"vb":16},
{"state":"036fd03aa2c71956a007e0ed40c15b86ccca170b7fe315d03c32bf4d81909ad3","uid":"omni/11","tag":"ext_01064_Q","kind":"Pure","pre_risk":"lower","n":3393,"block":4048,"step":14,"A":13,"B":14,"need_E":0,"fid":"m109","quant":"Q","mode":"qumix_k4v4","ta":320,"tb":14737,"vb":14737},
{"state":"976c81009b92950480e7ecc78a6fdad7731930d86e121f354dd9075616a431ca","uid":"lcb/67","tag":"ext_00510_K","kind":"Mixed","pre_risk":"lower","n":3395,"block":4865,"step":8,"A":13,"B":9,"need_E":0,"fid":"m090","quant":"K","mode":"dllm_kvq_k4v4","ta":356,"tb":374,"vb":374},
{"state":"8a8fb9b8ad332a3a502a9d72934a72c96d9ba07f513e36477ae5a13eab66024e","uid":"omni/3830","tag":"ext_01144_K","kind":"Pure","pre_risk":"high","n":3458,"block":5733,"step":1,"A":1,"B":0,"need_E":0,"fid":"m162","quant":"K","mode":"dllm_kvq_k4v4","ta":582,"tb":10696,"vb":10696},
{"state":"17cec3d19da80a7dd1bd347698191c2b008fa896cb7e2f20f3cd2b1b13c4cbf6","uid":"omni/74","tag":"ext_01175_Q","kind":"Mixed","pre_risk":"lower","n":3488,"block":4109,"step":1,"A":0,"B":1,"need_E":0,"fid":"m191","quant":"Q","mode":"qumix_k4v4","ta":518,"tb":1429,"vb":1429},
{"state":"3bdb98dbcdf1a431dfc8ced069e3b2e7caa31d32e9d18e14b309c4f563bfac3c","uid":"omni/3994","tag":"ext_01161_Q","kind":"Pure","pre_risk":"high","n":3673,"block":4331,"step":14,"A":19,"B":17,"need_E":0,"fid":"m183","quant":"Q","mode":"qumix_k4v4","ta":315,"tb":5005,"vb":5005},
{"state":"d6fb0967ac7aaad48b5b4c469caf09da57f05204a522d8df6ca3852ac4fce3f7","uid":"lcb/67","tag":"ext_00510_K","kind":"Pure","pre_risk":"lower","n":3678,"block":5313,"step":8,"A":9,"B":10,"need_E":1,"fid":"m091","quant":"K","mode":"dllm_kvq_k4v4","ta":327,"tb":3084,"vb":32739},
{"state":"ebb4dd35bc5a1706921502a1ca71d3523ab2fa36cd4bb76b67ca8842c43ac2e9","uid":"lcb/15","tag":"ext_00375_Q","kind":"Mixed","pre_risk":"lower","n":3776,"block":4730,"step":21,"A":24,"B":23,"need_E":0,"fid":"m062","quant":"Q","mode":"qumix_k4v4","ta":284,"tb":856,"vb":856},
{"state":"ba2deb4b03a485baede0b0395cde61e5cbe2ff46d05ca3835e790146608a1cdd","uid":"omni/11","tag":"ext_01064_Q","kind":"Mixed","pre_risk":"high","n":3996,"block":4720,"step":17,"A":21,"B":18,"need_E":1,"fid":"m110","quant":"Q","mode":"qumix_k4v4","ta":13968,"tb":2884,"vb":5648},
{"state":"f5ad0afbbbf07136a748eb082a0eb2a4ed6bba8b6a3a9cbf182267d70a0a879b","uid":"lcb/15","tag":"ext_00375_Q","kind":"Pure","pre_risk":"lower","n":4036,"block":5274,"step":21,"A":23,"B":24,"need_E":0,"fid":"m063","quant":"Q","mode":"qumix_k4v4","ta":50,"tb":70206,"vb":70206},
{"state":"2b28452a4cde729fee31a6324c6dd2ecb84de3b4154cb8722d499cb10ca7dbac","uid":"omni/3660","tag":"ext_01129_K","kind":"Pure","pre_risk":"lower","n":4047,"block":5108,"step":3,"A":4,"B":1,"need_E":0,"fid":"m137","quant":"K","mode":"dllm_kvq_k4v4","ta":2971,"tb":429,"vb":429},
{"state":"1904a1c371cd02950dfe51aa3a0e27820aa22f0cc9f9c0fa403196c4f3619e04","uid":"omni/74","tag":"ext_01174_K","kind":"Mixed","pre_risk":"high","n":4101,"block":4781,"step":4,"A":3,"B":5,"need_E":1,"fid":"m185","quant":"K","mode":"dllm_kvq_k4v4","ta":88561,"tb":320,"vb":84},
{"state":"5ee95afda46a62f7243d3ab0618d7b520d6ab9cc101ac6f15d9c777179cd6311","uid":"lcb/162","tag":"ext_00381_Q","kind":"Pure","pre_risk":"high","n":4149,"block":4586,"step":16,"A":19,"B":18,"need_E":1,"fid":"m069","quant":"Q","mode":"qumix_k4v4","ta":1477,"tb":1083,"vb":1156},
{"state":"263e93ccc3066f7e8516d2f9868599b6d5e0cd23c74dd66a51a07db6b804398d","uid":"lcb/103","tag":"ext_00260_Q","kind":"Mixed","pre_risk":"lower","n":4248,"block":5317,"step":2,"A":2,"B":4,"need_E":1,"fid":"m014","quant":"Q","mode":"qumix_k4v4","ta":8704,"tb":18,"vb":3207},
{"state":"86dacd83f1788b7602e11109ebc0cbcf3320746e4e6c1bbe5381ee7b7c38689c","uid":"lcb/148","tag":"ext_00349_K","kind":"Pure","pre_risk":"high","n":4259,"block":5410,"step":11,"A":11,"B":10,"need_E":0,"fid":"m048","quant":"K","mode":"dllm_kvq_k4v4","ta":594,"tb":6771,"vb":6771},
{"state":"fbb904a14c09417db7ff0eb7839c8f4c8a0f1588996e93402235a9b8e10be058","uid":"lcb/95","tag":"ext_00569_Q","kind":"Mixed","pre_risk":"high","n":4303,"block":5890,"step":2,"A":2,"B":1,"need_E":0,"fid":"m100","quant":"Q","mode":"qumix_k4v4","ta":284,"tb":4647,"vb":4647},
{"state":"8ec73565b4232b275589aa17cd50fe53653de25bf8cf2950aa25df6c11d9e1dd","uid":"lcb/67","tag":"ext_00511_Q","kind":"Pure","pre_risk":"lower","n":4326,"block":5985,"step":4,"A":12,"B":13,"need_E":0,"fid":"m095","quant":"Q","mode":"qumix_k4v4","ta":315,"tb":3084,"vb":3084},
{"state":"e13c902b684d24990071cc5db2f44911ff3ad39ecf34cfeff9614baaeaaa7c2e","uid":"lcb/106","tag":"ext_00265_K","kind":"Mixed","pre_risk":"high","n":4359,"block":6004,"step":10,"A":15,"B":14,"need_E":1,"fid":"m019","quant":"K","mode":"dllm_kvq_k4v4","ta":350,"tb":11,"vb":448},
{"state":"52ddffab18a08fbab5cea973fc64a129ad814dc92179c6c147e8466b891a8223","uid":"lcb/148","tag":"ext_00349_K","kind":"Mixed","pre_risk":"high","n":4362,"block":5538,"step":5,"A":7,"B":5,"need_E":1,"fid":"m049","quant":"K","mode":"dllm_kvq_k4v4","ta":1852,"tb":31340,"vb":3501},
{"state":"15a477a4731ddb7986bcb7db65669eddfe1930600d5038c056143daabc4924d7","uid":"lcb/110","tag":"ext_00275_Q","kind":"Mixed","pre_risk":"lower","n":4394,"block":6431,"step":2,"A":2,"B":1,"need_E":0,"fid":"m029","quant":"Q","mode":"qumix_k4v4","ta":13,"tb":7354,"vb":7354},
{"state":"d36eeb7bc3f81bcd79db61343bf2f0cbdd2b8694887d632076963b0a185711de","uid":"lcb/110","tag":"ext_00274_K","kind":"Mixed","pre_risk":"lower","n":4441,"block":5247,"step":6,"A":5,"B":9,"need_E":1,"fid":"m024","quant":"K","mode":"dllm_kvq_k4v4","ta":320,"tb":2392,"vb":13824},
{"state":"c6f6d7ba8256dbe75574cf3be3c3de3def91c39041d8810b4aa50034bddcacd2","uid":"lcb/110","tag":"ext_00274_K","kind":"Pure","pre_risk":"high","n":4480,"block":5279,"step":14,"A":18,"B":16,"need_E":1,"fid":"m025","quant":"K","mode":"dllm_kvq_k4v4","ta":2115,"tb":29994,"vb":2309},
{"state":"f0b49ea314731ad668419f0e9de3a1b4224f06af057b8568116f6a77aa75c592","uid":"lcb/103","tag":"ext_00259_K","kind":"Pure","pre_risk":"high","n":4551,"block":5541,"step":26,"A":13,"B":14,"need_E":0,"fid":"m011","quant":"K","mode":"dllm_kvq_k4v4","ta":37453,"tb":6788,"vb":6788},
{"state":"ffc8fd1c13a198cfa1e4d63a72e4fd595c12be27b5b47321bbac835cf2cd9bce","uid":"lcb/124","tag":"ext_00303_K","kind":"Mixed","pre_risk":"lower","n":4557,"block":6072,"step":6,"A":8,"B":7,"need_E":0,"fid":"m035","quant":"K","mode":"dllm_kvq_k4v4","ta":323,"tb":11,"vb":11},
{"state":"05b6302883cbef04f65ea9b3b9f51416e5694803499facec5bc3cbd560f80c0e","uid":"lcb/103","tag":"ext_00260_Q","kind":"Pure","pre_risk":"lower","n":4586,"block":5893,"step":14,"A":10,"B":11,"need_E":1,"fid":"m015","quant":"Q","mode":"qumix_k4v4","ta":3019,"tb":3019,"vb":600},
{"state":"e3775cf3c0050f81b1883af634446e8f9814d76f17a84dabcea5b67b7078f9af","uid":"omni/3903","tag":"ext_01154_Q","kind":"Mixed","pre_risk":"high","n":4604,"block":5682,"step":2,"A":3,"B":4,"need_E":1,"fid":"m174","quant":"Q","mode":"qumix_k4v4","ta":6303,"tb":5312,"vb":12822},
{"state":"6eca591d79b8358ed5ad3e9be98c5aad77223d02c84b101ddb5ce5254d0a27e0","uid":"omni/3660","tag":"ext_01129_K","kind":"Pure","pre_risk":"high","n":4944,"block":6324,"step":8,"A":17,"B":16,"need_E":1,"fid":"m138","quant":"K","mode":"dllm_kvq_k4v4","ta":11,"tb":11,"vb":21},
{"state":"df4f718f5cc1a5a8740fba35b7438601b557f257e4148cdb10fc7e4df2913564","uid":"omni/3830","tag":"ext_01144_K","kind":"Mixed","pre_risk":"lower","n":5029,"block":8581,"step":13,"A":25,"B":27,"need_E":1,"fid":"m163","quant":"K","mode":"dllm_kvq_k4v4","ta":2593,"tb":16,"vb":17},
{"state":"1d942825b16b4e9443ab48979204007ce99e91820f7d1b901ddda843d15e73b3","uid":"omni/11","tag":"ext_01064_Q","kind":"Pure","pre_risk":"high","n":5163,"block":6128,"step":17,"A":24,"B":21,"need_E":0,"fid":"m111","quant":"Q","mode":"qumix_k4v4","ta":21348,"tb":315,"vb":315},
{"state":"1f6460ef93aec3fd2390576963a103c938617c69bbc2d3a4b52898084b291bcb","uid":"lcb/110","tag":"ext_00275_Q","kind":"Pure","pre_risk":"lower","n":5215,"block":7455,"step":5,"A":9,"B":10,"need_E":0,"fid":"m030","quant":"Q","mode":"qumix_k4v4","ta":315,"tb":5424,"vb":5424},
{"state":"63ff06a80e6440709861855dfe24aa1a2c187d3548e48e7a8879626937c73a5b","uid":"omni/3660","tag":"ext_01129_K","kind":"Mixed","pre_risk":"lower","n":5319,"block":6996,"step":20,"A":24,"B":21,"need_E":0,"fid":"m139","quant":"K","mode":"dllm_kvq_k4v4","ta":382,"tb":16,"vb":16},
{"state":"3ad11b755fc124fa9ff2bd0e1264b3ad70093d668885fc4dc8581f2e59705f3d","uid":"lcb/95","tag":"ext_00569_Q","kind":"Mixed","pre_risk":"lower","n":5707,"block":7970,"step":5,"A":8,"B":4,"need_E":0,"fid":"m101","quant":"Q","mode":"qumix_k4v4","ta":68,"tb":705,"vb":705},
{"state":"1ff63e63f79ed7cec9976641250f2556d7e9d2baa3035027c6e62bef1f30109e","uid":"lcb/162","tag":"ext_00380_K","kind":"Mixed","pre_risk":"high","n":5757,"block":6346,"step":14,"A":14,"B":13,"need_E":1,"fid":"m066","quant":"K","mode":"dllm_kvq_k4v4","ta":9071,"tb":2058,"vb":1760},
{"state":"ca7e73903d28ea70c4903954e0b72ae8bd5a3e336bcfc72e54fcbad814a936f5","uid":"omni/74","tag":"ext_01174_K","kind":"Pure","pre_risk":"lower","n":5920,"block":7085,"step":20,"A":27,"B":26,"need_E":0,"fid":"m186","quant":"K","mode":"dllm_kvq_k4v4","ta":13,"tb":7192,"vb":7192},
{"state":"f0b7b549292e8f98c5c7f790777c844b3af181ba6c79c54ed55cefe7a6d6ae0b","uid":"lcb/27","tag":"ext_00431_Q","kind":"Mixed","pre_risk":"lower","n":5925,"block":7284,"step":19,"A":20,"B":21,"need_E":1,"fid":"m079","quant":"Q","mode":"qumix_k4v4","ta":714,"tb":1105,"vb":10767},
{"state":"da896c8a09e97e353a87b1acd4cd82f1aba725a8f4b2fa6162781ab829294969","uid":"omni/3994","tag":"ext_01160_K","kind":"Mixed","pre_risk":"high","n":6074,"block":7819,"step":20,"A":21,"B":20,"need_E":0,"fid":"m178","quant":"K","mode":"dllm_kvq_k4v4","ta":894,"tb":3735,"vb":3735},
{"state":"89e14b0710189cbee8793c39b081edd00f319625ab08788807a15d952539b72d","uid":"omni/3903","tag":"ext_01154_Q","kind":"Mixed","pre_risk":"lower","n":6626,"block":8434,"step":15,"A":28,"B":26,"need_E":1,"fid":"m175","quant":"Q","mode":"qumix_k4v4","ta":12822,"tb":17767,"vb":3040},
{"state":"cb6bc7f8e35f7b679dd0d98a7a0f4759e119c6de67e83a985eac7de401226eb0","uid":"lcb/162","tag":"ext_00380_K","kind":"Mixed","pre_risk":"lower","n":6965,"block":7722,"step":12,"A":16,"B":9,"need_E":0,"fid":"m067","quant":"K","mode":"dllm_kvq_k4v4","ta":386,"tb":315,"vb":315},
{"state":"1009b67f5730ff48e40025e149476fd2f70949b295f5f475b50c9ebe737a3cdb","uid":"omni/74","tag":"ext_01174_K","kind":"Pure","pre_risk":"high","n":7045,"block":8429,"step":24,"A":30,"B":31,"need_E":0,"fid":"m187","quant":"K","mode":"dllm_kvq_k4v4","ta":1817,"tb":9664,"vb":9664},
{"state":"9a04a0ad5fd81793fce5b72425a0a138f45f7fe273003e90e6c2b20973dabd0f","uid":"lcb/95","tag":"ext_00568_K","kind":"Pure","pre_risk":"lower","n":7131,"block":8482,"step":27,"A":27,"B":28,"need_E":1,"fid":"m099","quant":"K","mode":"dllm_kvq_k4v4","ta":1083,"tb":8473,"vb":53377},
{"state":"98dce2fecccce72d4a2ed34548a45b20bab18d4ecc2d275949dc2736d2a45c9c","uid":"lcb/110","tag":"ext_00274_K","kind":"Mixed","pre_risk":"high","n":7477,"block":8959,"step":7,"A":10,"B":9,"need_E":0,"fid":"m026","quant":"K","mode":"dllm_kvq_k4v4","ta":2309,"tb":279,"vb":279},
{"state":"7b388fcbbf427e4a2ff1ae47821d692d9262b6a35c823c3fab96458a225cb097","uid":"lcb/148","tag":"ext_00349_K","kind":"Pure","pre_risk":"lower","n":7770,"block":10146,"step":24,"A":31,"B":29,"need_E":0,"fid":"m050","quant":"K","mode":"dllm_kvq_k4v4","ta":11,"tb":320,"vb":320},
{"state":"d13815696053901eacebfddd6bde31640958fbd8adce049a0cbea144e59df15f","uid":"omni/3830","tag":"ext_01145_Q","kind":"Pure","pre_risk":"lower","n":9088,"block":17157,"step":20,"A":30,"B":29,"need_E":0,"fid":"m167","quant":"Q","mode":"qumix_k4v4","ta":4226,"tb":1590,"vb":1590},
{"state":"f0c9c4e3b4edd563546c41bec6620d2811a7b59636b8c721ae48cf394df4c7ab","uid":"lcb/110","tag":"ext_00274_K","kind":"Pure","pre_risk":"lower","n":9237,"block":11071,"step":24,"A":25,"B":26,"need_E":0,"fid":"m027","quant":"K","mode":"dllm_kvq_k4v4","ta":773,"tb":14937,"vb":14937},
{"state":"d162904bd6a4fe4bff18dd74e733ade60d1ec387b1d5caa2697d02e1c0d38297","uid":"lcb/95","tag":"ext_00569_Q","kind":"Pure","pre_risk":"high","n":9238,"block":12514,"step":24,"A":27,"B":25,"need_E":1,"fid":"m102","quant":"Q","mode":"qumix_k4v4","ta":73151,"tb":30,"vb":311},
{"state":"b9dbd219c73a286ec60686d512347706448f60bc388b7f49120b88bf18df9ccc","uid":"lcb/110","tag":"ext_00275_Q","kind":"Mixed","pre_risk":"high","n":9434,"block":12447,"step":19,"A":25,"B":27,"need_E":1,"fid":"m031","quant":"Q","mode":"qumix_k4v4","ta":714,"tb":8131,"vb":525},
{"state":"793077aae0ae18b4f3a025d0d9820d0bab458a3465916a8430f76882e7ead8e4","uid":"lcb/95","tag":"ext_00569_Q","kind":"Pure","pre_risk":"lower","n":9761,"block":13218,"step":18,"A":16,"B":19,"need_E":0,"fid":"m103","quant":"Q","mode":"qumix_k4v4","ta":6010,"tb":279,"vb":279},
{"state":"4e9ac1fe4cc9c93486017fca0ad67a790c3430588e256254d80c3baf17e36225","uid":"lcb/148","tag":"ext_00349_K","kind":"Mixed","pre_risk":"lower","n":9868,"block":13570,"step":6,"A":15,"B":14,"need_E":1,"fid":"m051","quant":"K","mode":"dllm_kvq_k4v4","ta":9,"tb":9,"vb":43595},
{"state":"f763fd69e4aea76501c23dcb6a81d19d8bf93c74f921e497de2a4445baae4831","uid":"omni/3994","tag":"ext_01160_K","kind":"Mixed","pre_risk":"lower","n":9984,"block":14443,"step":13,"A":13,"B":12,"need_E":1,"fid":"m179","quant":"K","mode":"dllm_kvq_k4v4","ta":429,"tb":738,"vb":1741},
{"state":"1f59f196ce08b2dd8c1b9cc58406ff5064085799fce0216d4a18522af47f399f","uid":"lcb/162","tag":"ext_00381_Q","kind":"Mixed","pre_risk":"high","n":11451,"block":14314,"step":4,"A":6,"B":3,"need_E":1,"fid":"m070","quant":"Q","mode":"qumix_k4v4","ta":374,"tb":582,"vb":2613},
{"state":"2f2e039b6de0e5d82f543223358d6a37fa5215eb154990b6df629e672c8b7fd6","uid":"lcb/162","tag":"ext_00381_Q","kind":"Mixed","pre_risk":"lower","n":12290,"block":15274,"step":5,"A":9,"B":8,"need_E":0,"fid":"m071","quant":"Q","mode":"qumix_k4v4","ta":18,"tb":220,"vb":220}
]
PLAN123
cat > "$w/worker.py" <<'PY123'
import os,sys,hashlib,copy,json,zipfile,gzip,shutil,tempfile,csv,time,re,io,importlib,signal,math
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
O=Path(__file__).resolve().parent
B=O.parent
R=O/'results'
P=B/'dream_attention_commit_0db22f27bf38'
CAP=24576
def guard():
 if shutil.disk_usage(O).free<20*2**30:raise SystemExit(75)
def sha(b):return hashlib.sha256(b).hexdigest()
def enc(a):return json.dumps(a,separators=(',',':'),allow_nan=False).encode()
def sig(a):return sha(enc(a))
def put(f,b):
 t=f.with_name('.'+f.name+'.tmp')
 with t.open('wb') as g:
  g.write(b);g.flush();os.fsync(g.fileno())
 os.replace(t,f)
def freeze(f,b):
 if f.exists():assert f.read_bytes()==b,f
 else:put(f,b)
def read(f):return json.loads(f.read_bytes())
def digest(f):
 with f.open('rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
def target(j,arm):return R/(j['fid']+'_'+arm)
def publish(d,m):
 put(d/'meta.json',enc(m));put(d/'DONE',digest(d/'meta.json').encode())
 d.rename(target(m,m['arm']))
def getmeta(j,arm):
 d=target(j,arm)
 if not d.exists():return None
 assert digest(d/'meta.json')==(d/'DONE').read_text()
 m=read(d/'meta.json')
 assert m['proto']==proto and (m['fid'],m['arm'])==(j['fid'],arm)
 assert m['result_sha']==digest(d/'result.json') and m['trace_sha']==digest(d/'trace.jsonl.gz')
 return m
def temp():return Path(tempfile.mkdtemp(dir=R,prefix='.partial_'))
def alias(j,arm,base,done):
 m=done[j['fid'],base]
 assert m['natural']==m['original'] and not m['forced']
 d=temp()
 for f in ['result.json','trace.jsonl.gz']:os.link(target(j,base)/f,d/f)
 publish(d,dict(m,arm=arm,kind='identical_'+base,seconds=0))
 done[j['fid'],arm]=getmeta(j,arm)
ARCHIVE_SHA='0efb1cb75f896c7e6c00e3d78d5502eef67cd010b2a2dc533e300384b1fc399c'
OLD=B/'dream_h94_deferred_24576_v1'/'h94.zip'
def rows(raw):
 with gzip.open(io.BytesIO(raw),'rb') as f:
  for line in f:
   a=json.loads(line)
   if type(a)==list:b,s,q,c,h,t,pred=[a[i] for i in [0,1,2,4,5,6,7]]
   else:b,s,q,c,h,t,pred=[a[k] for k in 'block step q chosen hidden tokens probs'.split()]
   w=[t[h.index(i)] for i in c] if type(a)==list else a.get('written',a.get('committed_tokens',[t[h.index(i)] for i in c]))
   yield [b,s,q,c,h,t,pred,w]
FULL=B/'dream_h115_full_bf_replay_v1'/'h115_full.zip'
FULL_SHA='19d1dcd06a6bb414ff38f4c0b2d8ba9a824b097e1d34521cea77015874bf69d1'
def native(jobs,full=FULL):
 global prompts,rt,ids
 assert digest(full)==FULL_SHA,'H115-Full checksum'
 prompts={};ids={};refs={}
 with zipfile.ZipFile(full) as z:
  rt=json.loads(z.read('runtime.json'));tokenized=rt.pop('prompts')
  src=json.loads(z.read('plan.json'))['jobs']
  for tag in sorted(set(j['tag'] for j in jobs)):
   guard()
   a=src[tag];raw=z.read('source/'+tag+'.jsonl.gz')
   assert a['sha']==sha(raw) and int(a['complete'])==1
   gates={v['n']:v for v in map(json.loads,gzip.decompress(z.read('traces/'+tag+'.jsonl.gz')).splitlines())}
   prompts[tag]=a['prompt'];ids[tag]=tokenized[tag]
   group={j['n']:j for j in jobs if j['tag']==tag}
   assert len(group)==4
   seq={};ph=hashlib.sha256();active={};locks={}
   for n,(b,s,q,c,h,t,p,w) in enumerate(rows(raw),1):
    assert q==c and w==[t[h.index(i)] for i in c]
    for i,v in zip(c,w):
     assert b+i>=0 and b+i not in seq
     seq[b+i]=v
    if n in group:
     j=group[n];g=gates[n]
     assert (j['uid'],j['quant'])==(a['uid'],a['quant'])
     assert (b,s,h,t,p,q[0])==tuple(g[k] for k in ('block','step','hidden','tokens','probs','qpos'))
     assert (b,s,q)==(j['block'],j['step'],[j['A']])
     assert j['state']==sig(['H200',j['uid'],j['quant'],ph.hexdigest(),b,s,h,t,p,q]),('state',tag,n)
     bp=g['bf_probs'];bt=g['bf_tokens']
     assert bp.count(max(bp))==1 and h[bp.index(max(bp))]==j['B']!=j['A']
     ix=[h.index(j[k]) for k in ('A','B')]
     assert [t[i] for i in ix]==[j['ta'],j['tb']]
     assert (j['kind']=='Pure')==all(t[i]==bt[i] for i in ix)
     assert (j['pre_risk']=='high')==(max(p)<=.30)
     refs[j['fid']]=g
     active[n]=[]
    for k in list(active):
     j=group[k];pos=j['B']
     assert b==j['block']
     active[k].append([b,s,q,c,h,t,p])
     if pos in c:
      v=w[c.index(pos)]
      assert v==j['vb'] and (v!=j['tb'])==bool(j['need_E']) and n>k
      locks[k]=dict(delay=n-k,pos=pos,original=j['tb'],natural=v,written=v,forced=False,path=sig(active.pop(k)))
    if n<max(group):ph.update(enc([b,s,q,c,h,t,p,w]))
   assert len(locks)==4 and int(a['steps'])==n
   tokens=[seq[i] for i in range(len(seq))]
   length=int(a['length'])
   assert sig(tokens)==a['sequence'],('sequence',tag,length,len(tokens))
   assert length<=CAP and (length==len(tokens) or tokens[length] in [151643,151645]),(tag,length,len(tokens),tokens[length:length+1])
   res=dict(token_ids=tokens[:length],length=length,eos=length<len(tokens),nfe=n)
   for k,j in group.items():
    if getmeta(j,'A'):continue
    d=temp();put(d/'trace.jsonl.gz',raw);save(d,j,'A',n,res,locks[k],'native_H115',0)
   if len(refs)%32==0:print('H115 verified',len(refs),'/192')
 freeze(O/'teacher.json',enc(refs))
 freeze(O/'prompts.json',enc(prompts))
 freeze(O/'prompt_ids.json',enc(ids))
 freeze(O/'runtime115.json',enc(rt))
def save(d,j,arm,n,res,lock,kind,seconds):
 put(d/'result.json',enc(res))
 publish(d,dict(fid=j['fid'],uid=j['uid'],tag=j['tag'],mode=j['mode'],arm=arm,kind=kind,category=j['kind'],risk=j['pre_risk'],proto=proto,fork=j['n'],passes=n,length=res['length'],eos=res['eos'],seconds=round(seconds,3),trace_sha=digest(d/'trace.jsonl.gz'),result_sha=digest(d/'result.json'),**lock))
def setup(old=OLD):
 global proto,pr,oldproto
 guard()
 assert digest(old)==ARCHIVE_SHA,'H94 checksum'
 with zipfile.ZipFile(old) as z:
  pr=json.loads(z.read('plan.json'));oldproto=json.loads(z.read('protocol.json'))
  freeze(O/'engine94.py',z.read('engine94.py'))
  freeze(O/'generation_utils.py.txt',z.read('generation_utils.py.txt'))
 assert oldproto['cap']==CAP and oldproto['temperature']==0
 jobs=read(O/'plan.json')
 assert len(jobs)==len(set(j['fid'] for j in jobs))==len(set(j['state'] for j in jobs))==192
 assert Counter(j['uid'].split('/')[0] for j in jobs)=={'omni':96,'lcb':96}
 assert len(set(j['uid'] for j in jobs))==24 and len(set(j['tag'] for j in jobs))==48
 assert len(set((j['uid'],j['quant'],j['kind'],j['pre_risk']) for j in jobs))==192
 assert sum(j['need_E'] for j in jobs)==90
 proto=sig([ARCHIVE_SHA,FULL_SHA,digest(O/'worker.py'),digest(O/'plan.json'),CAP,'H123B'])
 freeze(O/'protocol.json',enc(dict(sha=proto,h94=ARCHIVE_SHA,h115=FULL_SHA,cap=CAP,block=32,version='H123B',base=oldproto,grading='pending offline; never execute generated code')))
 return jobs
def commit(run,b,s,q,h,t,pred):
 j=run['job'];arm=run['arm'];left=arm in 'AE'
 run['passes']+=1
 i=run['passes'];n=j['n'];ch=q
 assert q and set(q)<=set(h) and len(h)==len(t)==len(pred)
 if i==n:
  assert (b,s,q)==(j['block'],j['step'],[j['A']]),('fork position drift',j['fid'],i,b,s,q)
  assert j['state']==sig(['H200',j['uid'],j['quant'],run['ph'].hexdigest(),b,s,h,t,pred,q]),('prefix drift',j['fid'],arm)
  assert [t[h.index(j[k])] for k in ('A','B')]==[j['ta'],j['tb']]
  ch=[j['A' if left else 'B']]
 written=[t[h.index(x)] for x in ch];forced=False
 if i<n:run['ph'].update(enc([b,s,q,ch,h,t,pred,written]))
 if i>=n and 'lock' not in run:
  assert b==j['block'],('uncommitted delayed position',j['fid'])
  pos=j['B' if left else 'A'];value=j['tb' if left else 'ta']
  run['path'].append([b,s,q,ch,h,t,pred])
  if pos in ch:
   natural=written[ch.index(pos)]
   assert i>n
   fingerprint=sig(run['path'])
   if left:assert natural==j['vb']
   if arm in 'CE':
    ref=getmeta(j,'A' if left else 'B')
    assert ref and fingerprint==ref['path'] and natural==ref['natural'],('post-fork drift',j['fid'],arm)
    forced=value!=natural
    written[ch.index(pos)]=value
   run['lock']=dict(delay=i-n,pos=pos,original=value,natural=natural,written=written[ch.index(pos)],forced=forced,path=fingerprint)
 for x,v in zip(ch,written):
  assert b+x>=0 and b+x not in run['tokens_by_pos']
  run['tokens_by_pos'][b+x]=v
 if ch!=q:run['changed']+=1
 return dict(n=i,block=b,step=s,hidden=h,tokens=t,probs=pred,q=q,chosen=ch,written=written,forced=forced)
def audited(j,arm):
 m=getmeta(j,arm)
 if not m:return
 d=target(j,arm);r=read(d/'result.json')
 assert m['length']==r['length']==len(r['token_ids'])<=CAP
 assert m['fork']==j['n'] and (m['uid'],m['mode'])==(j['uid'],j['mode'])
 assert m['pos']==j['B' if arm in 'AE' else 'A']
 assert m['original']==j['tb' if arm in 'AE' else 'ta']
 assert m['written']==(m['original'] if arm in 'CE' else m['natural'])
 assert m['forced']==(m['written']!=m['natural'])
 return m
def csvout(name,records):
 f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(records[0]))
 w.writeheader();w.writerows(records);put(O/name,f.getvalue().encode())
def report(jobs,done):
 c=Counter(x['kind'] for x in done.values())
 n=sum((j['fid'],'B') in done for j in jobs)
 extra=sum(m['original']!=m['natural'] for m in done.values() if m['arm']=='B')
 remaining=282+extra-c['generated']
 lines=[f'H123-B {len(done)}/768 slots | generated {c["generated"]} | B {n}/192 | additional C {extra} | remaining GPU {remaining}..{remaining+192-n}',str(dict(c))]
 pairs=[]
 for j in jobs:
  a,b,x,e=[done.get((j['fid'],arm)) for arm in 'ABCE']
  for l,r in [(a,e),(b,x)]:
   if r:assert l and l['path']==r['path'] and l['natural']==r['natural']
  pairs.append(dict(fid=j['fid'],uid=j['uid'],mode=j['mode'],category=j['kind'],risk=j['pre_risk'],fork=j['n'],B_ready=int(bool(b)),C_needed=int(b['original']!=b['natural']) if b else '',E_needed=j['need_E'],complete=int(all([a,b,x,e]))))
 for mode in ('qumix_k4v4','dllm_kvq_k4v4'):
  for category in ('Pure','Mixed'):
   sub=[v for v in pairs if v['mode']==mode and v['category']==category]
   lines.append(f'{mode} {category} quartets {sum(v["complete"] for v in sub)}/48')
 lines.append('Selected matched pilot. Scores pending independent grading. No generated code executed.')
 csvout('per_id.csv',list(done.values()));csvout('pairs.csv',pairs)
 put(O/'summary.txt',('\n'.join(lines)+'\n').encode())
 print(time.ctime(),lines[0],flush=True)
def prepare(jobs):
 native(jobs)
 assert rt['gen']==digest(O/'generation_utils.py.txt') and all(rt[k]==oldproto[k] for k in ['torch','model','revision'])
 freeze(O/'READY',proto.encode())
def resume(jobs):
 done={}
 for j in jobs:
  fid=j['fid']
  for arm in 'ABCE':
   m=audited(j,arm)
   if m:done[fid,arm]=m
  assert (fid,'A') in done
  for arm,base in [('E','A'),('C','B')]:
   m=done.get((fid,base))
   if m and (fid,arm) not in done and m['original']==m['natural']:alias(j,arm,base,done)
 report(jobs,done)
 return done
def verify_A(a):
 line=(a/'FINISHED').read_text().strip()
 assert re.fullmatch('[a-f0-9]{64}  h123a[.]zip',line) and digest(a/'h123a.zip')==line[:64],'H123-A checksum failed'
 with zipfile.ZipFile(a/'h123a.zip') as z:
  assert json.loads(z.read('protocol.json'))['version']=='H123A'
  assert sum(k.startswith('results/') and k.endswith('/DONE') for k in z.namelist())==148
  assert z.testzip() is None
 freeze(O/'parent.sha256',(line+'\n').encode())
 print('H123-A verified',line)
def execute(action):
 global tok,rt,prompts,ids
 if action=='parent':return verify_A(B/'dream_h123a_repair_24576_v1')
 jobs=setup()
 if action=='prepare':
  prepare(jobs)
  done=resume(jobs)
  print('H123-B CPU verified',len(done),'of 768')
  if len(done)<768:return
 else:
  assert action=='run' and (O/'READY').read_text()==proto
  rt=read(O/'runtime115.json');prompts=read(O/'prompts.json');ids=read(O/'prompt_ids.json')
  done=resume(jobs)
 load()
 import transformers
 assert str(torch.__version__)==rt['torch'] and transformers.__version__==rt['transformers']
 cfg=dict(revision=p.REV,trust_remote_code=True,local_files_only=True)
 tok=p.AutoTokenizer.from_pretrained(p.MODEL,**cfg)
 for tag,v in prompts.items():assert tok(v,add_special_tokens=False).input_ids==ids[tag],('prompt drift',tag)
 if len(done)<768:
  assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
  assert torch.cuda.device_count()==1 and 'H200' in torch.cuda.get_device_name(0)
  model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**cfg).cuda().eval()
  gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
  assert Path(gen.__file__).read_bytes()==(O/'generation_utils.py.txt').read_bytes()
  qm,params,ck=p.load_qumix()
  assert ck==pr['calibration'] and not getattr(model.config,'use_sliding_window',False)
  for j in jobs:
   fid=j['fid']
   for arm in 'BCE':
    if (fid,arm) in done:continue
    guard()
    if arm=='C' and done[fid,'B']['original']==done[fid,'B']['natural']:
     alias(j,'C','B',done)
    else:
     tm=time.monotonic();d=temp();r=start(j,arm)
     print(time.ctime(),'Start',j['uid'],j['mode'],fid,arm,d.name)
     with gzip.open(d/'trace.jsonl.gz','wb',compresslevel=2) as g:
      r['trace']=g
      res=scope['replay'](model,tok,gen,dict(mode=j['mode'],query_offsets=[]),policy['policy'],qm,params,prompts[j['tag']],branch=r)
     assert 'lock' in r and r['changed']==int(arm in 'BC') and r['lock']['forced']==(arm in 'CE')
     assert res['length']==len(res['token_ids'])<=CAP
     save(d,j,arm,r['passes'],res,r['lock'],'generated',time.monotonic()-tm)
     done[fid,arm]=audited(j,arm)
    report(jobs,done)
 assert len(done)==768
 print('Verifying all continuations')
 checkall(jobs,done)
 report(jobs,done)
 with gzip.open(O/'texts.jsonl.gz','wb') as f:
  for j in jobs:
   for arm in 'ABCE':
    guard()
    v=read(target(j,arm)/'result.json')
    f.write(enc(dict(fid=j['fid'],uid=j['uid'],arm=arm,mode=j['mode'],text=tok.decode(v['token_ids'],skip_special_tokens=False)))+b'\n')
 finalize()
def record(take,args,check,start,step,n,run):
 if run['passes']%32==0:guard()
 hidden,ids,prob=args[1:4]
 h=p.ids_where(hidden)
 a=commit(run,start-n,step+1,p.ids_where(take),h,ids[0,h].tolist(),prob[0,h].tolist())
 if a['forced']:
  lock=run['lock']
  ids[0,lock['pos']]=lock['written']
 run['trace'].write(enc(a)+b'\n')
 if a['q']==a['chosen']:return take
 z=torch.zeros_like(take);z[0,a['chosen']]=True
 return z
def start(j,arm):
 return dict(job=j,arm=arm,start=-1,step=-1,fork=j['n'],changed=0,passes=0,tokens_by_pos={},path=[],ph=hashlib.sha256())
def load():
 global p,torch,scope,pr,prompts,policy,proto
 guard()
 zf=B/'dream_h35_bf_audit_24576_v1'/'h35.zip'
 assert digest(zf)==pr['h35']
 z=zipfile.ZipFile(zf)
 assert (P/'probe.py').read_bytes()==z.read('source/probe.py')
 sys.path.insert(0,str(P))
 import probe as p
 import torch
 old=json.loads(z.read('protocol.json'))
 assert old['revision']==str(p.REV) and old['model']==str(p.MODEL) and old['cap']==CAP
 assert digest(p.QM/'calibration_k4v4.pt')==pr['calibration'] and digest(p.KV/'policy.json')==pr['policy']
 policy=p.read(p.KV/'policy.json')
 assert policy['v_bits']==4
 e=(O/'engine94.py').read_text()
 freeze(O/'generation_utils.py.txt',z.read('source/generation_utils.py'))
 scope=dict(vars(p),p=p,math=math,json=json,SimpleNamespace=SimpleNamespace,copy=copy,record=record)
 exec(compile(e,'engine94.py','exec'),scope)
 z.close()
def checkall(jobs,done):
 for j in jobs:
  for arm in 'ABCE':
   m=audited(j,arm)
   guard();assert m
   run=start(j,arm)
   for idx,(b,s,q,c,h,t,pred,written) in enumerate(rows((target(j,arm)/'trace.jsonl.gz').read_bytes()),1):
    a=commit(run,b,s,q,h,t,pred)
    assert a['chosen']==c and a['written']==written,(j['fid'],arm,idx)
   assert run['passes']==m['passes'] and all(m[x]==v for x,v in run['lock'].items())
   res=read(target(j,arm)/'result.json')
   assert all(run['tokens_by_pos'][i]==v for i,v in enumerate(res['token_ids']))
   done[j['fid'],arm]=m
def finalize():
 guard()
 files=[O/x for x in ['worker.py','engine94.py','plan.json','prompts.json','protocol.json','generation_utils.py.txt','per_id.csv','pairs.csv','summary.txt','runtime115.json','prompt_ids.json','teacher.json','texts.jsonl.gz','parent.sha256','queue.sh']]
 files+=sorted(f for f in R.glob('*/*') if f.is_file() and not f.parent.name.startswith('.'))
 assert len(files)==15+4*768
 guard()
 if shutil.disk_usage(O).free<20*2**30+sum(f.stat().st_size for f in files)+2**24:raise SystemExit(75)
 put(O/'SHA256.txt',''.join(digest(f)+'  '+f.relative_to(O).as_posix()+'\n' for f in files).encode())
 a=O/'h123b.zip';t=O/'.h123b.tmp'
 with zipfile.ZipFile(t,'w',allowZip64=True) as z:
  for f in files+[O/'SHA256.txt']:
   guard();z.write(f,f.relative_to(O).as_posix(),compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else zipfile.ZIP_DEFLATED)
 with zipfile.ZipFile(t) as z:assert z.testzip() is None
 t.replace(a)
 put(O/'FINISHED',(digest(a)+'  h123b.zip\n').encode())
 print((O/'summary.txt').read_text(),(O/'FINISHED').read_text())
if __name__=='__main__':execute(sys.argv[2])
PY123
cat > "$w/queue.sh" <<'SH123'
set -euo pipefail
py=$1
o=$2
locks=$3
trap 'echo "$(date -Is) H123-B queue exit $?"' EXIT
a="$o/../dream_h123a_repair_24576_v1"
while :; do
 (( $(df -B1 --output=avail "$o" | tail -1) >= 21474836480 )) || exit 75
 if [[ -s "$a/FINISHED" && -f "$a/queue.lock" ]] && flock -sn "$a/queue.lock" true; then break; fi
 echo "$(date -Is) Waiting for verified H123-A completion. No GPU reserved."
 if [[ ! -e "$a/queue.lock" ]] || flock -sn "$a/queue.lock" true; then
  echo "H123-A inactive or missing. Check its log and resume A if needed."
 fi
 sleep 30
done
"$py" -B -P -u "$o/worker.py" "$o" parent
"$py" -B -P -u "$o/worker.py" "$o" prepare
[[ ! -s "$o/FINISHED" ]] || exit 0
declare -A cooldown=()
oom=0
while :; do
 (( $(df -B1 --output=avail "$o" | tail -1) >= 21474836480 )) || exit 75
 while read -r i uuid mem mode name; do
  [[ "$i" =~ ^[3-6]$ && "$name" == *H200* && "$mode" == Default && "$uuid" == GPU-* && "$mem" =~ ^[0-9]+$ ]] || continue
  (( mem>=40960 && SECONDS>=${cooldown[$i]:-0} )) || continue
  exec 8>>"$locks/$uuid.lock"
  if flock -n 8; then
   log=$(mktemp "$o/gpu${i}_XXXXXX.log")
   echo "$(date -Is) H123-B GPU=$i UUID=$uuid free=$mem MiB | $log"
   rc=0
   CUDA_VISIBLE_DEVICES="$uuid" "$py" -B -P -u "$o/worker.py" "$o" run >"$log" 2>&1 || rc=$?
   tail -n 16 "$log"
   exec 8>&-
   if (( rc==0 )); then test -s "$o/FINISHED"; exit 0; fi
   if (( rc==75 )); then exit 75; fi
   if grep -Eiq 'CUDA out of memory|cudaErrorMemoryAllocation|OutOfMemoryError' "$log"; then
    oom=$((oom+1))
    (( oom<=6 )) || { echo "OOM retry limit reached; resume with same command";exit "$rc"; }
    cooldown[$i]=$((SECONDS+300))
    echo "OOM $oom; retry pending jobs only, GPU $i cooldown 300 s"
    continue
   fi
   exit "$rc"
  fi
  exec 8>&-
 done < <(timeout 30 nvidia-smi --query-gpu=index,uuid,memory.free,compute_mode,name --format=csv,noheader,nounits | tr -d ',' | sort -k3,3nr)
 echo "$(date -Is) Waiting for Default H200 GPU 3-6 >=40 GiB"
 sleep 45
done
SH123
(
 cd "$w"
 sha256sum -c - <<'CHECK123'
953f641a095086b83444190af758fa146e614e212ee1dba71005004c1634ba40  plan.json
71e47aaa65db4373d9e7604858f93501fff997354c6c9995e6a5a8e635680a05  worker.py
15ab09093222fc61a5930559b06b4e6097b9b3f5addd8c459d4c3347c7de6650  queue.sh
CHECK123
)
"$py" -I -B -c 'import sys;compile(open(sys.argv[1]).read(),sys.argv[1],"exec")' "$w/worker.py"
bash -n "$w/queue.sh"
for f in worker.py queue.sh plan.json; do
 if [[ -e "$o/$f" ]]; then cmp "$w/$f" "$o/$f"; else cp -n "$w/$f" "$o/$f"; fi
done
log="$w/queue.log"
nohup bash "$o/queue.sh" "$py" "$o" "$locks" </dev/null >"$log" 2>&1 9>&9 &
pid=$!
echo "H123-B PID=$pid | Q + K | after verified H123-A | matched24 | 282-474 new | cap 24576"
echo "H200 3-6 Default, one GPU, >=40 GiB | disk reserve 20 GiB"
echo "Monitor: tail -f $log"
echo "Summary: $o/summary.txt | GPU logs: $o/gpu*.log"
echo "Results: $o/per_id.csv $o/pairs.csv $o/results"
echo "Archive: $o/h123b.zip | Checksum: $o/FINISHED"
sleep 8
tail -n 12 "$log"
if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; fi
)
